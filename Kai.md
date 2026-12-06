# Kai.md — StructureRAG Project Guide

## Project Description

StructureRAG is a deterministic Retrieval-Augmented Generation (RAG) library that replaces embedding-based retrieval with structure-based matching using **Holistic Structural Forms (HSF)**. It transforms unstructured text into hierarchical structures (Document → Section → Paragraph → Sentence → Word), enabling full traceability to source documents, hallucination detection, and lossless text reconstruction — all without a vector database.

Retrieval is pure lexical and has **no model dependencies**: inverted index + BM25 + deterministic synonym expansion. The only optional ML dependency is `sentence-transformers`, used *solely* for `CrossEncoderReranker` (opt-in). There is one retrieval implementation. Dense embeddings and RRF fusion were removed — they measured zero effect on retrieval quality and cost 92ms/query. See "Removed" below.

## Build / Test / Dev Commands

```powershell
# Install in editable mode
pip install -e .

# Optional extras
pip install -e .[pdf]      # PDF support (pdfplumber)
pip install -e .[rerank]   # cross-encoder reranking only (sentence-transformers)
pip install -e .[all]      # everything

# Run tests
python -m pytest tests/ -q

# Run benchmarks (no self-referential corpus; see benchmarks/benchmark.py)
python benchmarks/benchmark.py            # includes the dense MiniLM reference
python benchmarks/benchmark.py --quick    # skip the dense reference

# Run example
python examples/basic_usage.py
```

## Architecture Overview

### Data Flow

```text
text ──> StructureBuilder ──> HSF (document_id → sentence_N → word features)
                                 │
                                 └── InvertedIndex (corpus-wide BM25)
                                        │
                    Claim ──> GroundingVerifier <── ranking (score order)
                                │  per-term licensing gate (fail closed)
                                └──> CitationEngine ──> GroundedAnswer
```

One `StructureRetriever` serves the entire corpus; an optional `Reranker` may
reorder after ranking.

### Subsystems

| Subsystem | Purpose | Key Files |
|-----------|---------|-----------|
| **Core** | HSF data structures, text→HSF, multi-hop reasoning | `core/hsf.py`, `core/builder.py`, `core/reasoner.py` |
| **Retrieval** | Corpus-level inverted index, BM25 (lexical only) | `grounding/retriever.py` |
| **Reranking** | Rule-based + cross-encoder rerankers | `grounding/reranker.py` |
| **Grounding** | Claim verification (fail-closed), citations | `grounding/verifier.py`, `grounding/citation.py` |
| **Loaders** | Document import (text, PDF) | `loaders/text.py`, `loaders/pdf.py` |
| **Semantic** | Synonym expansion, morphology, phrase matching | `semantic.py` |
| **Main API** | Unified interface | `structurerag.py` |

### Key Directories

```text
structurerag/
├── structurerag/           # Main package
│   ├── core/
│   │   ├── hsf.py          # HolisticStructuralForm, Elementary/CompositeFeature
│   │   ├── builder.py      # StructureBuilder, PatternMiner
│   │   └── reasoner.py     # MultiHopReasoner
│   ├── grounding/
│   │   ├── retriever.py    # StructureRetriever, InvertedIndex (BM25)
│   │   ├── reranker.py     # StructureReranker, CrossEncoderReranker
│   │   ├── verifier.py     # GroundingVerifier
│   │   └── citation.py     # CitationEngine
│   ├── loaders/            # text.py, pdf.py
│   ├── semantic.py         # SemanticExpander, PhraseMatcher
│   └── structurerag.py     # StructureRAG facade
├── tests/                  # 4 test modules
├── examples/basic_usage.py
└── benchmarks/benchmark.py
```

## Conventions

### Naming Patterns
- **Classes**: `HolisticStructuralForm`, `StructureBuilder`, `StructureRetriever`, `GroundingVerifier`
- **Features**: `ElementaryFeature` (atomic), `CompositeFeature` (hierarchical)
- **Methods**: `add_document()`, `search()`, `query()`, `verify_answer()`

### Design Patterns
- **Deterministic IDs**: feature IDs are `sha256(f"{document_id}:{type}:{value}:{position}")[:16]`. The document ID is part of the hash, so IDs are unique across a corpus.
- **Composite children, two ways**: a *sentence* stores children inline (`children` **and** `child_ids`, kept in sync). The *document* composite stores children by ID only (`child_ids`). Never assume one field is populated — check `feature_type`.
- **Builder Pattern**: `StructureBuilder` constructs HSF from text.
- **Dataclasses**: heavy use for immutable data structures.

### Gotchas

- **Feature IDs are `{document_id}_s{n}`**, e.g. `doc_1_s0`. Sentence IDs are sequential, not content-hashed.
- **Query normalization** strips stop words before search (`_normalize_query()` in `structurerag.py`).
- **Search thresholds**: `search()` defaults to `fuzzy_threshold=0.20` on the squashed score scale. Ranking uses the raw BM25 sum; the reported `SearchResult.score` is a monotonic squash (`raw/(raw+1)`) so order survives. A single-document corpus yields low BM25 by construction (N=1 ⇒ idf≈0.29), so a one-sentence doc scores ≈0.22 squashed — near the cut. Expected, not a bug. Threshold↔raw equivalents live in `structurerag/grounding/SCORING.md`.
- **`remove_document()` rebuilds the whole inverted index.** BM25 document frequency cannot be corrected by subtraction.
- **`SearchResult.metadata` is a copy** plus a `document_id` key. Mutating it will not corrupt the HSF.
- **`get_by_id` / `search_by_structure` span the corpus**, resolving a bare feature ID through the `_key_of` map (`feature_id -> (document_id, feature_id)`). `_parent_of` is keyed by the `(doc, id)` tuple and is used only by `_get_feature_path`.
- **Morphology is suffix-stripping only.** `add_morphology_rule(suffix, replacement, min_stem_length)`. The `min_stem_length` guard (default 3) stops `"is"` → `"i"`.
- **`build_index()` runs eagerly** in `add_document`/`remove_document`, so the index always reflects the collection. No lazy build remains.
- **No git repository** in this directory.

## Verification is fail-closed

The verifier grounds a claim by **per-term licensing**, not by antonym lookup or token-overlap scoring. Every content term in the claim must be accounted for by a *single* supporting passage (the term itself, a morphological variant, or a synonym). Anything left over is an unexplained term and blocks the claim.

- `VerificationResult.unexplained_terms` names exactly which words the corpus cannot account for. It surfaces through `query()` (in `hallucinated_segments`) and `verify_answer()` (in `hallucinations`).
- Grounding is **per-passage, never pooled**: one passage must entail the whole claim. Pooling across retrieved passages would let an unrelated sentence "explain" a term.
- A fabricated word (nothing it contradicts, simply absent from the corpus) is caught here. An antonym list cannot catch that class — the word contradicts nothing. This replaced the old fail-open scoring that accepted such claims at confidence 1.0.
- Trade-off (deliberate): a genuine paraphrase using a word the synonym list doesn't know is now *refused* — more false negatives, far fewer false positives. Correct bias for a hallucination detector.

## Entry Points

| Purpose | Path |
|---------|------|
| **Main API** | `structurerag/structurerag.py` — `StructureRAG` |
| **HSF Core** | `structurerag/core/hsf.py` — `HolisticStructuralForm` |
| **Text → HSF** | `structurerag/core/builder.py` — `StructureBuilder.build()` |
| **Search** | `structurerag/grounding/retriever.py` — `StructureRetriever.search()` |
| **Multi-hop** | `structurerag/core/reasoner.py` — `MultiHopReasoner.reason_about()` |
| **Verification** | `structurerag/grounding/verifier.py` — `GroundingVerifier.verify_claim()` |
| **Semantic** | `structurerag/semantic.py` — `SemanticExpander`, `PhraseMatcher` |
| **Public API** | `structurerag/__init__.py` |

Back-compat aliases: `EnhancedSemanticExpander`, `EnhancedPhraseMatcher`, `create_enhanced_expander`, `create_enhanced_phrase_matcher` are exported from `structurerag/__init__.py`. `EnhancedStructureRetriever` is defined in `structurerag/grounding/retriever.py` only — import it from there.

Removed (do not resurrect):
- `Context` / `ContextGraph` — the builder populated the graph but nothing read it.
- `HSF.get_depth()`, `load_text_chunks()`, `load_pdf_chunks()` — no callers.
- **`DenseIndex`, `enable_dense`, `dense_model`, `_apply_dense_ordering`, `_reciprocal_rank_fusion`** — dense retrieval. Measured zero effect (identical nDCG/recall/MRR to BM25 on every query group) and cost ~92ms/query; it also auto-enabled whenever `sentence-transformers` was installed. `tests/test_hybrid.py` was deleted with it. A real hybrid (RRF as a *selector* that admits dense-only candidates) would be new work, not a restoration.

## Usage Examples

```python
from structurerag import StructureRAG, StructureReranker, CrossEncoderReranker

rag = StructureRAG()                                  # lexical BM25, zero ML deps
rag = StructureRAG(reranker=StructureReranker())      # + rule-based rerank
rag = StructureRAG(reranker=CrossEncoderReranker())   # + cross-encoder (needs sentence-transformers)

doc_id = rag.add_document("Your document text here", title="My Document")

answer = rag.query("What is this about?")
print(answer.answer, answer.is_fully_grounded, answer.grounding_confidence)

rag.search("keyword query", document_ids=[doc_id], top_k=3)
report = rag.verify_answer("A claim to check", document_ids=[doc_id])
print(report['hallucinations'])          # each names its unexplained_terms
rag.reconstruct_text(doc_id)             # byte-exact source
rag.reason("multi hop question")         # graph traversal
```

## Performance Characteristics

Two benchmarks, two questions.

**Public benchmark** (`benchmarks/beir.py`, zero-shot, external corpora, market-standard metrics):

| Method | SciFact nDCG@10 | SciFact Rec@100 | ms/query |
|--------|----------------:|----------------:|---------:|
| BM25 (textbook) | 68.5% | 91.4% | 24 |
| **StructureRAG (doc-level)** | **69.0%** | **91.9%** | **11** |
| StructureRAG (sentence + max-agg) | 58.5% | 89.1% | 23 |
| StructureRAG (doc + cross-encoder) | 67.8% | 92.4% | 905 |
| Dense MiniLM | 63.7% | 92.8% | 9 |

(SciFact/NFCorpus, 200 queries, all methods in one harness run with numpy
vectorized scoring; full tables incl. reranker rows in `benchmarks/beir_full.txt`,
history in `benchmarks/baseline_speed.txt` / `final_speed.txt` /
`doc_level_speed.txt`. TREC-COVID (171k docs) is out of scope for this
machine: indexing it exhausted RAM, grew the pagefile until the system disk
filled, and crashed the host. Do not attempt on 32GB.)

**The sentence-aggregation gap is closed** (2026-12-06): `search_documents()`
ranks whole documents with textbook Okapi BM25 where a document's tf is the
sum of its sentences' tfs (doc-level df, doc-level avgdl, punctuation tokens
excluded). It matches or beats the textbook baseline (69.0 vs 68.5 nDCG@10 on
SciFact, 35.4 vs 35.1 on NFCorpus) at ~2x lower query cost, on the same index
— no second tokenization. Max-aggregating sentence scores remains available
but loses ~10 nDCG because it discards the tf a document accumulates across
sentences; that was the measured root cause of the old ranking gap. Doc-level
scoring is pinned by `TestDocLevelScoring` in `tests/test_regression.py`
(order + scores vs from-scratch textbook math, aggregates vs the sentence
index).

**Reranking findings (BEIR, doc-level candidates, over-fetch 3x):** the
rule-based `StructureReranker` is actively harmful on documents (37.4 nDCG@10
on SciFact vs 69.0 without; 31.3 on NFCorpus) — its phrase/coverage heuristics
were built for sentence-sized passages. The `CrossEncoderReranker` is a wash
on SciFact (67.8, slightly below doc-level alone) and the best method on
NFCorpus (38.5, above textbook BM25's 35.1 and dense's 34.4) at 40-65x the
query cost. Default recommendation: no reranker.

**numpy fast path:** when numpy is importable, both scorers run on per-word
(row_ids, tf) arrays with summation order preserved, so raw scores are
bit-identical to the pure-Python path (pinned by
`TestOptimizerEquivalence`/`TestDocLevelScoring` numpy-vs-Python tests).
numpy is optional; without it the library falls back to the Python loop.

The three speed passes are pinned by `TestOptimizerEquivalence`: order and
scores equal the uncached reference math. Home benchmark: 0.10 ms/q
(textbook BM25: 0.09).

**Home benchmark** (`benchmarks/benchmark.py`, 48 sentences / 6 topics / 38 queries):

| Method | nDCG@5 | Recall@5 | MRR@5 | ms/query |
|--------|-------:|---------:|------:|---------:|
| BM25 (textbook) | 68.2% | 73.7% | 66.4% | 0.04 |
| **StructureRAG (BM25)** | **66.9%** | **68.4%** | **66.4%** | **0.13** |
| Dense MiniLM | 81.1% | 94.7% | 76.5% | 9.5 |

The value is not retrieval ranking — it is what no baseline provides: source
path + char offsets on every result, deterministic ordering, byte-exact
reconstruction, and a fail-closed verifier (10/10 contradictions refused, 0
lies accepted, 4/4 off-corpus refused).

**Verifier scope (measured on SciFact):** retrieval puts the gold document in
the top-20 for 37/40 natural queries, but `verify_answer` cites it for only
1/40. The per-term licensing gate requires *one passage to account for every
term* — right for claim-sized hallucination checking, wrong for grading
natural questions over a corpus. Use `search()` for QA evidence;
`verify_answer()` for claim grounding. This is a product boundary, not a bug.

## When to Use What

- **Default (`StructureRAG()`)**: lexical BM25, deterministic, zero ML dependencies. Best when queries share vocabulary with the corpus.
- **`reranker=StructureReranker()`**: rule-based precision, still zero ML deps. Over-fetches 3× then prunes; scores are raw logits.
- **`reranker=CrossEncoderReranker()`**: highest precision, needs `sentence-transformers`. Scores are sigmoid-squashed logits, bounded to 0..1.
- **True paraphrase-heavy workloads**: this library is not the right tool; a dense/semantic index wins on recall. Stated limit of embedding-free retrieval.

## Testing

```powershell
python -m pytest tests/ -q                            # 136 passed (~30s)
python -m pytest tests/test_regression.py -v          # 61 tests, the defect guards
```

`tests/test_regression.py` guards every fixed defect: lossless reconstruction (200-case fuzz + JSON round-trip), chunked-document indexing, score honesty (relevance magnitudes, not rank artifacts), corpus-level statistics, synonym double-counting, "verification always runs", and the fail-closed licensing gate (`TestFailClosedVerification`). No skips — the only skipped test (the old `DenseIndex` availability guard) was removed with dense retrieval.
