# StructureRAG

**Deterministic retrieval-augmented generation with full source traceability. No embeddings. No vector database.**

StructureRAG turns text into a hierarchical structure (document > sentence > word), indexes it with BM25, and can verify any claim against it. Every result carries its exact source path and character offsets. Same corpus, same query, same answer, every time.

```python
from structurerag import StructureRAG

rag = StructureRAG()
rag.add_document("StructureRAG uses BM25 for deterministic retrieval. "
                 "Unlike embedding-based RAG, it provides full traceability.")

results = rag.search("deterministic retrieval", top_k=3)
for r in results:
    print(f"{r.score:.2f}  {r.path}  {r.content}")

answer = rag.query("What does StructureRAG use for retrieval?")
print(answer.answer, answer.is_fully_grounded, answer.grounding_confidence)

report = rag.verify_answer("StructureRAG uses embeddings for retrieval.")
print(report["hallucinations"])  # caught: 'embeddings' is not in the corpus
```

## Installation

```bash
pip install -e .            # core, zero dependencies
pip install -e .[pdf]       # + PDF loading
pip install -e .[rerank]    # + cross-encoder reranking
pip install -e .[nli]       # + optional NLI rescue layer (see below)
pip install -e .[all]       # everything
```

Python 3.10+. The core library has no dependencies. `sentence-transformers` is used only if you explicitly pass `reranker=CrossEncoderReranker()` or `nli=NLIRater()`.

### NLI rescue layer (opt-in, measured negative on RAGTruth)

`nli=NLIRater()` attaches a tiny local entailment cross-encoder that re-judges refused claims: if some source sentence *entails* the claim, the lexical refusal is lifted (paraphrase, not fabrication). Words only - numbers are never rescued. It is off by default and costs nothing when off.

**Measured verdict (RAGTruth test split, 1435 refused-claim pairs):** it does not work. Three checkpoints (`nli-deberta-v3-xsmall`, `nli-deberta-v3-small`, `nli-MiniLM2-L6-H768`) give gold-hallucinated refusals a *median* P(entailment) of 0.96-0.99 - the same as clean refusals. A tiny NLI model scores paraphrase compatibility, and a hallucinated sentence is usually a near-copy of a real one with one unsupported insertion, which the model forgives: it scores "Over 25,000 people have fought Ebola infections" to "...with over 10,000 fatalities" at 0.999. Enabling the rescue on the first 300 samples moved claim-level F1 from 40.2 to 30.8. The deterministic salience gate is the better discriminator. Probe: `benchmarks/nli_probe.py`.

## What you get

| Capability | How |
|---|---|
| Document search | `search_documents()` - document-level BM25, tf accumulates across a document's sentences |
| Sentence search | `search()` - points at exact sentences with char offsets |
| Claim verification | `verify_answer()` / `verify_claim()` - fail-closed per-term licensing |
| Hallucination detection | `detect_hallucinations()` - names the exact unexplained words |
| Number checking | `unverified_numbers` - canonical comparison (`3,000` == `3000`, `3.50` == `3.5`), no fuzzy path |
| Deterministic repair | `repair` - refused claim corrected against its judging passage, with citation |
| Span-level output | `VerificationResult.spans` - char-offset regions marked grounded or not, no model |
| Citations | `CitationEngine` - source references for every grounded segment |
| Multi-hop reasoning | `reason()` - graph traversal across the hierarchy |
| Lossless reconstruction | `reconstruct_text(doc_id)` - byte-exact source text |
| Export / import | `export_hsf()` / `import_hsf()` - plain JSON, deterministic IDs |

## How verification works

A claim is grounded only if **one single passage** accounts for **every content term** - the term itself, a morphological variant, or a synonym. Anything left over is reported in `unexplained_terms` and the claim is refused. Grounding is never pooled across passages. This makes the verifier deliberately conservative: a genuine paraphrase using a word the synonym list does not know is refused. Correct bias for a hallucination detector.

For QA over a corpus use `search()`. Use `verify_answer()` for claim-sized grounding checks.

### Span-level output

Every verification result marks which parts of the claim the corpus accounts for, as character offsets - the same output shape as encoder-based detectors like LettuceDetect, without a model:

```python
result = rag.verifier.verify_claim(Claim(id="c", text=claim, start_pos=0, end_pos=len(claim)))
for s in result.spans:
    print("OK " if s.grounded else "BAD", s.start, s.end, s.terms, claim[s.start:s.end])
# BAD 40 57 ['titanium', 'bearing']  titanium bearing.
```

Offsets are relative to the claim text. Ungrounded spans list the content words no single passage licensed; spans tile the claim from its first content word to the end.

### Number checking

Numbers are verified strictly, against the same passage that accounts for the words. Spellings compare canonically - `3,000` equals `3000`, `3.50` equals `3.5`, `007` equals `7` - but there is no fuzzy path: `5000 RPM` against a corpus of `3000 RPM` is a different fact, and unit conversion is deliberately out of scope (`3 km` never satisfies `3000 m`). Failed numbers land in `unverified_numbers` on the result, the hallucination report, and `to_dict()`, and block verification.

### Deterministic repair

A refused claim comes back with a corrected version proposed from the very passage the gate judged it against. Anchors are the claim's licensed content words; the passage token closest to an anchor becomes the replacement. No model, no generation, fully reproducible - and honest: terms the passage cannot fix stay untouched, and the source passage rides along as the citation.

```python
report = rag.verify_answer("The turbine uses a titanium bearing.")
print(report["hallucinations"][0]["repair"])
# {'text': 'The turbine uses a bronze bearing.',
#  'replacements': [{'from': 'titanium', 'to': 'bronze'}],
#  'source': {'content': 'The turbine uses a bronze bearing .', ...}}
```

## API

```python
rag = StructureRAG(reranker=None)  # or StructureReranker() / CrossEncoderReranker()

doc_id = rag.add_document(text, title="Overview")   # or document_id="my-id"
doc_id = rag.add_file("paper.pdf", title="Paper")   # .txt or .pdf
rag.remove_document(doc_id)                          # rebuilds the index

rag.search(query, top_k=5, document_ids=["doc_1"])   # sentence results
rag.search_documents(query, top_k=5)                 # whole-document ranking
rag.query(question)                                  # GroundedAnswer
rag.verify_answer(claim, document_ids=[doc_id])      # dict with hallucinations
rag.reason("multi hop question", max_hops=3)
rag.reconstruct_text(doc_id)
```

## Architecture

```
structurerag/
  core/       hsf.py (structure), builder.py (text to HSF), reasoner.py
  grounding/  retriever.py (BM25 inverted index), verifier.py, citation.py, reranker.py
  loaders/    text.py, pdf.py
  semantic.py synonym expansion, morphology, phrase matching
  structurerag.py   StructureRAG facade
```

One retriever serves the whole corpus; BM25 statistics (document frequency, average length) are corpus-wide, so hits in different documents rank on the same scale. Feature IDs are deterministic hashes, so exports are reproducible.

## Performance

Zero-shot on public BEIR datasets (200 queries; `python benchmarks/beir.py`):

| SciFact | nDCG@10 | Recall@100 | ms/query |
|---|---:|---:|---:|
| BM25 (textbook) | 68.5 | 91.4 | 24 |
| **StructureRAG (doc-level)** | **68.7** | **91.9** | **11** |
| Dense MiniLM | 63.7 | 92.8 | 9 |

StructureRAG matches or beats the textbook BM25 baseline on SciFact and NFCorpus (35.5 vs 35.1) at about half the query cost - and adds source paths, deterministic ordering, byte-exact reconstruction, and fail-closed verification, which no baseline provides. Dense embeddings and rank fusion were measured and removed: zero effect on retrieval quality, ~92 ms/query cost.

Default recommendation: no reranker. The rule-based reranker hurts document ranking; the cross-encoder wins only on NFCorpus at 40-65x the cost.

## Tests and benchmarks

```bash
pip install -e .[dev]
python -m pytest tests/ -q            # 178 tests (+4 more with the mcp extra)
python benchmarks/benchmark.py --quick
python benchmarks/ragtruth.py --limit 100
python examples/basic_usage.py
```

### Hallucination detection on RAGTruth (honest numbers)

We ran the LettuceDetect protocol (span-level precision/recall/F1, overlap matching) on the full RAGTruth test split (2700 samples) with a new corpus-level auditing mode: the whole source passage is one evidence, ordinary paraphrased vocabulary is tolerated, and only proper nouns and numbers can flag a span. Result, ~2 minutes on CPU with no model:

| RAGTruth test | precision | recall | F1 |
|---|---:|---:|---:|
| **StructureRAG span-level (all)** | 11.9% | 21.9% | **15.5%** |
| StructureRAG span-level (QA) | 19.0% | 30.2% | 23.3% |
| StructureRAG claim-level (all) | 50.3% | 76.5% | 60.7% |
| LettuceDetect-Large (span, reference) | 80.7% | 77.7% | **79.2%** |

That gap is the measured shape of the product boundary. The refusals our verifier makes on clean text are overwhelmingly legitimate paraphrases ("follows" for "came after", "criticized" for "attacked") - exactly what an NLI model like LettuceDetect resolves and a lexical system cannot. What the lexical gate *does* catch deterministically at zero cost are fabricated entities and wrong numbers attached to an otherwise-supported story (claim-level F1 59.9). If your hallucinations are paraphrase-shaped, you need a model; if they are fabricated facts, strict grounding finds them with no model and no GPU. Both statements are now measured, not claimed.

```bash
python benchmarks/ragtruth.py          # full test split, ~2 min on CPU
```

## MCP server

Give any MCP client (Claude Desktop, editors, agents) a persistent StructureRAG knowledge base over stdio:

```bash
pip install "structurerag[mcp]"
structurerag-mcp --state ./srstate
```

Tools: `load_folder` (index every .txt/.pdf), `add_text`, `search`, `search_documents`, `verify` (spans, numbers, repair), `reconstruct`, `list_documents`, `stats`. Every indexed document persists as HSF JSON in the state directory and survives restarts.

Example client config:

```json
{
  "mcpServers": {
    "structurerag": {
      "command": "structurerag-mcp",
      "args": ["--state", "C:/data/srstate"]
    }
  }
}
```

## Limitations

- Purely lexical: paraphrase-heavy workloads where queries share no vocabulary with the corpus need a semantic index. That is the stated trade for determinism and speed.
- The verifier needs the synonym/morphology lists to know a paraphrase; unknown wording is refused, not guessed.
- Indexing is O(corpus); `remove_document` rebuilds the index.

## License

MIT - see [LICENSE](LICENSE).
