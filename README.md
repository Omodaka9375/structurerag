# StructureRAG

**Deterministic Retrieval-Augmented Generation via Holistic Structural Forms**

StructureRAG replaces embedding-based retrieval with deterministic structure-based matching using BM25 scoring, providing full traceability and zero hallucination risk from non-deterministic vector similarity.

- ✅ **Full traceability** — every answer traced to exact source locations
- ✅ **Deterministic results** — same query always produces the same answer
- ✅ **Hallucination detection** — a claim is grounded only if the corpus accounts for every one of its terms
- ✅ **BM25 scoring** — proven lexical ranking, no ML required
- ✅ **Semantic expansion** — synonym-aware matching without embeddings

## Installation

```bash
pip install -e .
```

Optional dependencies:
```bash
pip install pdfplumber                  # PDF support
pip install sentence-transformers       # cross-encoder reranking (optional)
```

`sentence-transformers` is never required. Retrieval is lexical (BM25) only. The
library uses `sentence-transformers` solely for `CrossEncoderReranker`, which you
opt into explicitly:

```python
from structurerag import StructureRAG, CrossEncoderReranker
rag = StructureRAG(reranker=CrossEncoderReranker())
```

## Quick Start

```python
from structurerag import StructureRAG

rag = StructureRAG()

# Add documents
rag.add_document(
    "StructureRAG uses BM25 scoring for deterministic retrieval. "
    "Unlike embedding-based RAG, it provides full traceability.",
    title="Overview"
)

# Search with BM25 + semantic expansion
results = rag.search("deterministic retrieval", top_k=3)
for r in results:
    print(f"Score: {r.score:.2f} | {r.content}")

# Query with grounding
answer = rag.query("What is StructureRAG?")
print(f"Answer: {answer.answer}")
print(f"Grounded: {answer.is_fully_grounded}")
print(f"Confidence: {answer.grounding_confidence:.2f}")
```

## Core Concepts

### Holistic Structural Form (HSF)

HSF transforms text into a hierarchical structure preserving exact positions:

```
Document
  └── Sentence (with char offsets)
        └── Word (ElementaryFeature)
```

Each feature has a deterministic ID (SHA-256 of content + position), enabling lossless reconstruction.

### BM25 Retrieval

Instead of vector similarity, StructureRAG uses BM25 scoring:

- **IDF weighting** — rare terms score higher
- **Term frequency saturation** — k1=1.5 prevents spam
- **Document length normalization** — b=0.75
- **Semantic expansion** — synonym-aware matching (opt-in)

## API Reference

### StructureRAG (Core)

```python
rag = StructureRAG()

# Document management
doc_id = rag.add_document(text, title="My Doc")
doc_id = rag.add_file("path/to/file.pdf", title="From PDF")  # text or PDF
rag.remove_document(doc_id)

# Search (BM25 + semantic expansion, auto-normalizes queries)
results = rag.search("query terms", top_k=5, fuzzy_threshold=0.3)

# Search for whole DOCUMENTS (document-level BM25, tf accumulates
# across a document's sentences; same index, no extra setup)
docs = rag.search_documents("query terms", top_k=5)

# Query with grounding
answer = rag.query("What is X?")

# Verify answers (detects contradictions and hallucinations)
report = rag.verify_answer("Some claim to verify")

# Multi-hop reasoning across documents
reasoning = rag.reason("concept to trace", max_hops=3)

# Export/Import
rag.export_hsf(doc_id, "knowledge.json")
rag.import_hsf("knowledge.json", "imported_doc")
```

## Architecture

```
structurerag/
├── core/
│   ├── hsf.py              # HSF data structures
│   ├── builder.py          # Text → HSF (position-aware)
│   └── reasoner.py         # Multi-hop reasoning
├── grounding/
│   ├── retriever.py        # BM25 + inverted index (lexical)
│   ├── reranker.py         # Rule-based and cross-encoder rerankers
│   ├── verifier.py         # Claim verification
│   └── citation.py         # Citation generation
├── loaders/
│   ├── text.py             # Text file loader
│   └── pdf.py              # PDF loader
├── semantic.py             # Synonym expansion + phrase matching
└── structurerag.py         # Main API
```

### Corpus-level indexing

One retriever serves the whole collection. BM25 statistics — collection size,
document frequency, average result length — are computed across every
document, so a hit in one document and a hit in another sit on the same scale
and can be ranked against each other.

```python
rag.search("deterministic retrieval", document_ids=["doc_1"])  # narrow the search
rag.remove_document("doc_1")                                   # re-indexes the rest
```

### Lossless reconstruction

Every token records the literal source gap that precedes it, so rebuilding the
text restores punctuation and whitespace exactly rather than re-joining words
with single spaces.

```python
doc_id = rag.add_document("Hello world. Second  sentence here!", title="Demo")
rag.reconstruct_text(doc_id)
# 'Hello world. Second  sentence here!'
```

## Performance

**Public benchmark** — `python benchmarks/beir.py` runs zero-shot retrieval
on real BEIR datasets (SciFact, NFCorpus, TREC-COVID) with the market-standard
nDCG@10 / Recall@100, against the same baselines:

| SciFact | nDCG@10 | Recall@100 | ms/query |
|---------|-------:|-----------:|---------:|
| BM25 (textbook) | 68.5% | 91.4% | 24 |
| **StructureRAG (doc-level)** | **69.0%** | **91.9%** | **11** |
| StructureRAG (sentence + max-agg) | 58.5% | 89.1% | 23 |
| Dense MiniLM | 63.7% | 92.8% | 9 |

Honest read: `search_documents()` ranks whole documents with document-level
BM25 (a document's term frequency accumulates across its sentences) and
matches or beats the textbook baseline on both SciFact (69.0 vs 68.5) and
NFCorpus (35.4 vs 35.1), at roughly half the query cost — while keeping source
paths, deterministic ordering, and byte-exact reconstruction. Ranking whole
documents by their single best sentence (`search()` + max-aggregation) loses
~10 nDCG points for exactly that reason: it discards the tf a document
accumulates across sentences. Use `search_documents()` for corpus-level
retrieval; keep `search()` when results must point at exact sentences.

Reranking (optional, `reranker=` constructor arg): the rule-based reranker is
harmful on whole documents (37.4 nDCG@10 on SciFact vs 69.0 without); the
cross-encoder is the best method on NFCorpus (38.5) but slightly below
doc-level BM25 on SciFact (67.8) at 40-65x the query cost. Default: none.

**What no baseline does:** every result carries a document-to-sentence source
path and character offsets, ordering is deterministic, documents reconstruct
byte-for-byte, and the fail-closed verifier refuses 10/10 contradictions and
all off-corpus claims, naming the exact unexplained word.

**Verifier scope:** the per-term licensing gate is built for claim-sized
hallucination checking, not for grading natural questions over a corpus — on
SciFact it cites gold evidence for 1/40 natural queries while retrieval finds
it in the top-20 for 37/40. Use `search()` for QA evidence; `verify_answer()`
for claim grounding.

Run `python benchmarks/benchmark.py --quick` to skip the dense baseline on the
home benchmark.

## Running Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

## Running Benchmarks

```bash
# Full run (includes the dense MiniLM baseline)
python benchmarks/benchmark.py

# Skip the dense baseline (no model download)
python benchmarks/benchmark.py --quick
```

## License

MIT License