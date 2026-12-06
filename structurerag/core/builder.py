"""
Structure Builder: Transforms unstructured text into HSF representation.

The builder processes text through these levels:
- Word level (elementary features), with the exact source separator recorded
- Sentence level (composite features)
- Document level (composite feature)

Feature IDs embed the document ID, so several documents can be merged into one
corpus-level index without ID collisions.
"""

import re
from typing import List, Dict, Optional, Tuple, Any, Iterator
from hashlib import sha256
from .hsf import ElementaryFeature, CompositeFeature, HolisticStructuralForm


class StructureBuilder:
    """
    Builds Holistic Structural Forms from unstructured text.

    Each sentence becomes a composite feature whose children are the word
    features that fall inside its character range. Words are elementary
    features carrying their own offsets and the literal gap that preceded them,
    which is what makes lossless reconstruction possible.
    """

    # Numbers ('3.5', '1,000') are one word token: a decimal point inside a
    # number is punctuation in context, not a separator.
    _TOKEN_RE = re.compile(r'\b\d[\d,]*(?:\.\d+)?\b|\b\w+\b|[^\w\s]')
    # A '.' between digits is a decimal point, never a sentence boundary.
    _SENTENCE_RE = re.compile(r'(?:\d[.](?=\d)|[^.!?])*[.!?]+')

    def __init__(self, document_id: str = None):
        self.document_id = document_id or sha256(b"auto").hexdigest()[:12]
        self.hsf = HolisticStructuralForm(document_id=self.document_id, title="")
        self._position_counter = 0
        self._sentence_counter = 0

    def build(self, text: str, title: str = "") -> HolisticStructuralForm:
        """
        Build HSF from raw text.

        Args:
            text: The unstructured text to transform
            title: Optional document title

        Returns:
            Complete HolisticStructuralForm representation
        """
        self.hsf = HolisticStructuralForm(document_id=self.document_id, title=title)
        self._position_counter = 0
        self._sentence_counter = 0

        self._ingest(text, base_offset=0)
        return self.hsf

    def build_from_chunks(self, chunks: List[str],
                          chunk_type: str = "paragraph") -> HolisticStructuralForm:
        """
        Build HSF from pre-split text chunks.

        Each chunk is ingested as an ordinary slice of text, so it yields the
        same sentence composite features as :meth:`build`. Chunked documents are
        therefore searchable through exactly the same path as whole documents.

        The gaps between caller-supplied chunks are not knowable, so chunks are
        joined with a single space during reconstruction.

        Args:
            chunks: Pre-split text pieces, in source order
            chunk_type: Label recorded in sentence metadata as ``chunk_type``

        Returns:
            Complete HolisticStructuralForm representation
        """
        self.hsf = HolisticStructuralForm(document_id=self.document_id, title="")
        self._position_counter = 0
        self._sentence_counter = 0

        for chunk_num, (offset_in_text, chunk) in enumerate(self._iter_with_offsets(chunks)):
            # Chunks are joined by a single space; see the docstring.
            leading_sep = None if chunk_num == 0 else ' '
            self._ingest(chunk, base_offset=offset_in_text,
                         chunk_type=chunk_type, leading_sep=leading_sep)

        if not self.hsf.composite_features:
            return self.hsf

        self._attach_document()
        return self.hsf

    @staticmethod
    def _iter_with_offsets(chunks: List[str]) -> Iterator[Tuple[int, str]]:
        """Yield (base_offset, chunk) with chunks joined by a single space."""
        offset = 0
        for i, chunk in enumerate(chunks):
            yield offset, chunk
            offset += len(chunk) + (1 if i < len(chunks) - 1 else 0)

    def _ingest(self, text: str, base_offset: int, chunk_type: Optional[str] = None,
                leading_sep: Optional[str] = None) -> None:
        """Tokenize one slice of text and attach its sentences to the HSF."""
        words = self._tokenize(text, base_offset=base_offset, leading_sep=leading_sep)
        sentences = self._split_sentences(text, base_offset=base_offset)
        self._build_hierarchy(words, sentences, chunk_type=chunk_type)

        # Whitespace after the last token survives no token, so it is recorded on
        # the HSF. The last slice ingested wins, which is the document's tail.
        self.hsf.metadata['trailing'] = text[self._last_token_end:]

        # A document composite is created once, after the final slice is in.
        if chunk_type is None:
            self._attach_document()

    def _attach_document(self) -> None:
        """Create the document-level composite over every sentence built so far."""
        sentence_ids = [
            fid for fid, feat in self.hsf.composite_features.items()
            if feat.feature_type == 'sentence'
        ]
        if not sentence_ids or f"document_{self.document_id}" in self.hsf.composite_features:
            return

        doc_id = f"document_{self.document_id}"
        document = CompositeFeature(
            id=doc_id,
            feature_type='document',
            child_ids=sentence_ids,
            context="Root document",
        )
        self.hsf.add_composite_feature(document)
        self.hsf.add_hierarchy(doc_id, sentence_ids)

    def _make_id(self, feature_type: str, value: str, position: int) -> str:
        """Deterministic ID, unique across documents in a corpus."""
        content = f"{self.document_id}:{feature_type}:{value}:{position}"
        return sha256(content.encode()).hexdigest()[:16]

    def _tokenize(self, text: str, base_offset: int = 0,
                  leading_sep: Optional[str] = None) -> List[ElementaryFeature]:
        """
        Tokenize text into word features.

        ``metadata['sep']`` holds the literal source characters between the
        previous token and this one, which is what lets reconstruction restore
        punctuation spacing instead of assuming a single space.

        ``leading_sep`` overrides the separator before the very first token. It
        is ``None`` for whole documents, so their leading whitespace survives,
        and ``' '`` for chunks after the first, which are joined by a space.
        """
        words: List[ElementaryFeature] = []
        prev_local_end = 0
        self._last_token_end = 0

        for m in self._TOKEN_RE.finditer(text):
            token = m.group()
            if not token.strip():
                continue

            sep = text[prev_local_end:m.start()]
            if not words and leading_sep is not None:
                sep = leading_sep

            position = self._position_counter
            feature = ElementaryFeature(
                id=self._make_id('word', token, position),
                value=token,
                feature_type='word',
                position=position,
                metadata={
                    'char_start': base_offset + m.start(),
                    'char_end': base_offset + m.end(),
                    'sep': sep,
                },
            )
            prev_local_end = m.end()
            self._last_token_end = m.end()
            self._position_counter += 1

            self.hsf.add_elementary_feature(feature)
            words.append(feature)

        return words

    def _split_sentences(self, text: str,
                         base_offset: int = 0) -> List[Tuple[int, int, str]]:
        """
        Split text into sentences with character offset tracking.

        Returns list of (char_start, char_end, sentence_text) tuples.
        """
        sentences = []
        last_end = 0

        for m in self._SENTENCE_RE.finditer(text):
            sentence = m.group().strip()
            if sentence:
                sentences.append((base_offset + m.start(),
                                  base_offset + m.end(), sentence))
            last_end = m.end()

        # Handle trailing text without sentence-ending punctuation
        if last_end < len(text):
            trailing = text[last_end:]
            if trailing.strip():
                sentences.append((base_offset + last_end,
                                  base_offset + len(text), trailing.strip()))

        return sentences

    def _build_hierarchy(self, words: List[ElementaryFeature],
                         sentences: List[Tuple[int, int, str]],
                         chunk_type: Optional[str] = None) -> None:
        """Assign each word to the sentence whose character range contains it."""
        if not sentences:
            return

        assigned: List[List[ElementaryFeature]] = [[] for _ in sentences]
        sent_idx = 0
        for word in words:
            char_start = word.metadata['char_start']
            while sent_idx < len(sentences) - 1 and char_start >= sentences[sent_idx][1]:
                sent_idx += 1
            assigned[sent_idx].append(word)

        for local_num, (start_pos, end_pos, sentence_text) in enumerate(sentences):
            sentence_id = f"{self.document_id}_s{self._sentence_counter}"
            self._sentence_counter += 1

            metadata: Dict[str, Any] = {
                'char_start': start_pos,
                'char_end': end_pos,
            }
            if chunk_type is not None:
                metadata['chunk_type'] = chunk_type

            sentence = CompositeFeature(
                id=sentence_id,
                feature_type='sentence',
                context=f"Sentence {sentence_id}",
                metadata=metadata,
            )
            for word in assigned[local_num]:
                sentence.add_child(word)
                self.hsf.add_hierarchy(sentence_id, [word.id])

            self.hsf.add_composite_feature(sentence)

    def get_structure_stats(self) -> Dict[str, int]:
        """Get statistics about the built structure."""
        return self.hsf.get_structure_summary()


class PatternMiner:
    """
    Discovers recurring structural patterns in HSF.

    - Identifies common patterns across composite features
    - Creates reusable structural templates
    """

    def __init__(self):
        self.patterns: Dict[str, List[str]] = {}  # signature -> list of feature IDs

    def mine(self, hsf: HolisticStructuralForm, min_frequency: int = 2) -> Dict[str, int]:
        """
        Mine recurring patterns from HSF.

        Args:
            hsf: The HSF to analyze
            min_frequency: Minimum occurrences to consider a pattern

        Returns:
            Dictionary of pattern signatures to occurrence counts
        """
        pattern_counts: Dict[str, int] = {}

        for feat_id, feature in hsf.composite_features.items():
            sig = feature.structural_signature
            pattern_counts[sig] = pattern_counts.get(sig, 0) + 1
            self.patterns.setdefault(sig, []).append(feat_id)

        return {sig: count for sig, count in pattern_counts.items()
                if count >= min_frequency}

    def get_pattern_templates(self, hsf: HolisticStructuralForm) -> List[Dict[str, Any]]:
        """
        Get reusable templates for frequent patterns.

        Returns templates that can be used for faster matching and compression.
        """
        templates = []
        frequent = self.mine(hsf, min_frequency=2)

        for sig, occurrences in frequent.items():
            for feature in hsf.composite_features.values():
                if feature.structural_signature == sig:
                    templates.append({
                        'signature': sig,
                        'type': feature.feature_type,
                        'occurrences': occurrences,
                        'example_children': [c.value for c in feature.children[:3]]
                    })
                    break

        return templates
