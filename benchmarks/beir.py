"""
BEIR-style zero-shot retrieval evaluation.

Runs StructureRAG against public BEIR datasets and reports the market-standard
metrics: nDCG@10 and Recall@100, exactly as BEIR defines them (graded relevance,
rank-aware). The corpus is real, external, and unrelated to this library — the
opposite of a self-referential benchmark.

Datasets   BeIR/{Name}/corpus + queries via HuggingFace `datasets`; qrels from
           the BeIR/{name}-qrels repo (test split), the canonical relevance
           labels. Downloaded once, cached by HF.
Baselines  TF-IDF (sklearn), textbook Okapi BM25 (K1=1.5, b=0.75), dense
           MiniLM — same family as benchmarks/benchmark.py, so numbers are
           comparable within one harness.
Metrics    nDCG@10, Recall@100 (BEIR headline pair: ranking quality and
           whether the candidate pool ever contained the answer), Recall@10.
           Also MRR@10 for continuity with benchmarks/benchmark.py.

Usage
    python benchmarks/beir.py                    # all datasets, all methods
    python benchmarks/beir.py --quick           # skip the dense baseline
    python benchmarks/beir.py --datasets scifact # one dataset
    python benchmarks/beir.py --queries 200     # cap queries per dataset
"""

import argparse
import importlib.util
import math
import re
import time
from collections import Counter
from typing import Callable, Dict, List, Tuple

from structurerag import StructureRAG, StructureReranker, CrossEncoderReranker

DATASETS = {
    "scifact": {"corpus": "BeIR/SciFact", "qrels": "scifact"},
    "nfcorpus": {"corpus": "BeIR/nfcorpus", "qrels": "nfcorpus"},
    "trec-covid": {"corpus": "BeIR/TREC-COVID", "qrels": "trec-covid"},
}

TOP_K = 100  # Recall@100 needs a top-100 ranking; nDCG/MRR read the first 10.


# ─── Data loading ────────────────────────────────────────────────────────────

def load_beir(name: str) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Dict[str, int]]]:
    """Load corpus, test queries, and test qrels for one BEIR dataset."""
    from datasets import load_dataset

    spec = DATASETS[name]
    corpus_ds = load_dataset(spec["corpus"], "corpus", split="corpus")
    queries_ds = load_dataset(spec["corpus"], "queries", split="queries")

    corpus = {row["_id"]: (row["title"] + " " + row["text"]).strip()
              for row in corpus_ds}
    queries = {row["_id"]: row["text"] for row in queries_ds}

    import requests
    qrels_url = f"https://huggingface.co/datasets/BeIR/{spec['qrels']}-qrels/raw/main/test.tsv"
    response = requests.get(qrels_url, timeout=60)
    response.raise_for_status()

    qrels: Dict[str, Dict[str, int]] = {}
    for line in response.text.splitlines()[1:]:
        qid, did, score = line.split("\t")
        qrels.setdefault(qid, {})[did] = int(score)

    # Only test queries that have relevance labels.
    queries = {qid: text for qid, text in queries.items() if qid in qrels}
    return corpus, queries, qrels


# ─── BEIR metrics (graded relevance) ─────────────────────────────────────────

def ndcg_at_k(ranked: List[str], relevant: Dict[str, int], k: int) -> float:
    """nDCG@k with graded gains and log2 discount, as BEIR defines it."""
    dcg = sum((2 ** relevant[did] - 1) / math.log2(i + 2)
               for i, did in enumerate(ranked[:k]) if did in relevant)
    ideal = sorted((2 ** s - 1 for s in relevant.values()), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked: List[str], relevant: Dict[str, int], k: int) -> float:
    hits = sum(1 for did in ranked[:k] if did in relevant)
    return hits / len(relevant) if relevant else 0.0


def mrr_at_k(ranked: List[str], relevant: Dict[str, int], k: int) -> float:
    for i, did in enumerate(ranked[:k]):
        if did in relevant:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(rank_fn: Callable[[str], List[str]], queries: Dict[str, str],
              qrels: Dict[str, Dict[str, int]]) -> Dict[str, float]:
    ndcgs, recalls10, recalls100, mrrs, times = [], [], [], [], []
    for qid, text in queries.items():
        relevant = qrels[qid]
        start = time.perf_counter()
        ranked = rank_fn(text)
        times.append((time.perf_counter() - start) * 1000)
        # rank_fn may return fewer than TOP_K; metrics only read what exists.
        ndcgs.append(ndcg_at_k(ranked, relevant, 10))
        recalls10.append(recall_at_k(ranked, relevant, 10))
        recalls100.append(recall_at_k(ranked, relevant, 100))
        mrrs.append(mrr_at_k(ranked, relevant, 10))
    n = max(1, len(queries))
    return {
        "ndcg@10": 100 * sum(ndcgs) / n,
        "recall@10": 100 * sum(recalls10) / n,
        "recall@100": 100 * sum(recalls100) / n,
        "mrr@10": 100 * sum(mrrs) / n,
        "ms/q": sum(times) / n,
    }


# ─── Baselines ────────────────────────────────────────────────────────────────

def _tokens(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


class TfidfBaseline:
    name = "TF-IDF (sklearn)"

    def __init__(self, corpus: Dict[str, str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._ids = list(corpus)
        self._vec = TfidfVectorizer(sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        self._matrix = self._vec.fit_transform(corpus[i] for i in self._ids)

    def rank(self, query: str) -> List[str]:
        import numpy as np
        sims = np.asarray((self._matrix @ self._vec.transform([query]).T).todense()).ravel()
        order = np.argsort(-sims)[:TOP_K]
        return [self._ids[i] for i in order if sims[i] > 0]


class TextbookBM25:
    """Okapi BM25, textbook formula. The control for StructureRAG's scorer."""

    name = "BM25 (textbook)"
    K1, B = 1.5, 0.75

    def __init__(self, corpus: Dict[str, str]):
        self._ids = list(corpus)
        postings = [Counter(_tokens(corpus[i])) for i in self._ids]
        self._postings = postings
        lengths = [sum(c.values()) for c in postings]
        self._lengths = lengths
        self._avgdl = sum(lengths) / max(1, len(lengths))
        self._df = Counter()
        for c in postings:
            self._df.update(set(c))
        self._n = len(self._ids)

    def rank(self, query: str) -> List[str]:
        scores = [0.0] * self._n
        for term in set(_tokens(query)):
            df = self._df.get(term, 0)
            if not df:
                continue
            idf = math.log((self._n - df + 0.5) / (df + 0.5) + 1)
            for i, counts in enumerate(self._postings):
                tf = counts.get(term, 0)
                if not tf:
                    continue
                scores[i] += idf * tf * (self.K1 + 1) / (
                    tf + self.K1 * (1 - self.B + self.B * self._lengths[i] / self._avgdl))
        order = sorted(range(self._n), key=lambda i: (-scores[i], self._ids[i]))
        return [self._ids[i] for i in order[:TOP_K] if scores[i] > 0]


class DenseMiniLM:
    name = "Dense MiniLM"

    def __init__(self, corpus: Dict[str, str]):
        from sentence_transformers import SentenceTransformer
        self._ids = list(corpus)
        model = SentenceTransformer("all-MiniLM-L6-v2")
        self._model = model
        self._emb = model.encode([corpus[i] for i in self._ids],
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False)

    def rank(self, query: str) -> List[str]:
        import numpy as np
        q = self._model.encode([query], normalize_embeddings=True,
                               convert_to_numpy=True)[0]
        sims = self._emb @ q
        order = np.argsort(-sims)[:TOP_K]
        return [self._ids[i] for i in order]


class StructureRagBeir:
    """
    StructureRAG over the BEIR corpus, ranked back to corpus IDs.

    BEIR scores document retrieval; StructureRAG retrieves sentences. A
    document's score is its best sentence's BM25 score — standard
    max-aggregation from sentence retrieval back to document retrieval.
    Retrieval over-fetches so no document is cut before aggregation, and ties
    break on corpus ID so ordering is deterministic.

    Titles are skipped on purpose: the baselines index title+text, and matching
    them exactly keeps the comparison honest.
    """

    name = "StructureRAG (BM25)"

    def __init__(self, corpus: Dict[str, str]):
        self._ids = list(corpus)
        self._pos_of = {cid: i for i, cid in enumerate(self._ids)}
        self._rag = StructureRAG()

        # The corpus ID is the registry key, so a retrieved sentence maps back
        # to its BEIR corpus ID through the position it was added at.
        for pos, (cid, text) in enumerate(corpus.items()):
            self._rag.add_document(text, document_id=f"c{pos}")

    def rank(self, query: str) -> List[str]:
        # The fuzzy threshold is 0: a document whose every sentence scores
        # below the default 0.3 still belongs in the Recall@100 pool, and
        # cutting it would silently cap recall.
        results = self._rag.search(query, top_k=TOP_K * 10, fuzzy_threshold=0.0)
        best: Dict[str, float] = {}
        for r in results:
            doc = r.metadata.get("document_id")
            if doc is None:
                continue
            if doc not in best or r.score > best[doc]:
                best[doc] = r.score
        ranked = sorted(best, key=lambda d: (-best[d], d))[:TOP_K]
        return [self._ids[int(d[1:])] for d in ranked]

    def rank_docs(self, query: str) -> List[str]:
        """Document-level BM25 over the same index (no extra index time).

        search_documents scores a document with textbook Okapi BM25 where tf
        accumulates across the whole document — the exact thing sentence
        max-aggregation loses. No fuzzy cut: the Recall@100 pool needs every
        doc with a positive score.
        """
        results = self._rag.search_documents(query, top_k=TOP_K)
        return [self._ids[int(r.feature_id[1:])] for r in results
                if r.score > 0]

    def rank_docs_with(self, reranker):
        """Doc-level ranking + a reranking stage (shares the same index).

        Over-fetches 3x TOP_K candidates, lets the reranker re-score them
        against the full document text, keeps the top TOP_K.
        """
        def _rank(query: str) -> List[str]:
            results = self._rag.search_documents(query, top_k=TOP_K * 3)
            results = reranker.rerank(query, results, top_k=TOP_K)
            return [self._ids[int(r.feature_id[1:])] for r in results
                    if r.score > 0]
        return _rank

    def _id_to_pos_inv(self, doc_id: str) -> int:
        return int(doc_id[1:])


# ─── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS),
                        choices=list(DATASETS))
    parser.add_argument("--quick", action="store_true", help="skip the dense baseline")
    parser.add_argument("--queries", type=int, default=0,
                        help="cap queries per dataset (0 = all)")
    args = parser.parse_args()

    dense_ok = not args.quick and importlib.util.find_spec("sentence_transformers")

    for name in args.datasets:
        corpus, queries, qrels = load_beir(name)
        if args.queries:
            queries = dict(list(queries.items())[:args.queries])

        print(f"\n{'=' * 78}")
        print(f"  {name}: {len(corpus)} docs / {len(queries)} test queries")
        print(f"{'=' * 78}")

        methods: List[Tuple[str, Callable[[str], List[str]], float]] = []

        started = time.perf_counter()
        methods.append(("TF-IDF (sklearn)", TfidfBaseline(corpus).rank,
                        (time.perf_counter() - started) * 1000))

        started = time.perf_counter()
        methods.append(("BM25 (textbook)", TextbookBM25(corpus).rank,
                        (time.perf_counter() - started) * 1000))

        started = time.perf_counter()
        rag = StructureRagBeir(corpus)
        methods.append(("StructureRAG (BM25)", rag.rank,
                        (time.perf_counter() - started) * 1000))

        # Same index, document-level scoring; no additional index time.
        methods.append(("StructureRAG (doc-level)", rag.rank_docs, 0.0))

        # Reranking stages over the doc-level candidate list (same index).
        methods.append(("StructureRAG (doc+rule rerank)",
                        rag.rank_docs_with(StructureReranker()), 0.0))
        if dense_ok:  # cross-encoder needs sentence-transformers, same gate
            methods.append(("StructureRAG (doc+cross-encoder)",
                            rag.rank_docs_with(CrossEncoderReranker()), 0.0))

        if dense_ok:
            started = time.perf_counter()
            methods.append(("Dense MiniLM", DenseMiniLM(corpus).rank,
                            (time.perf_counter() - started) * 1000))

        print(f"\n{'method':22} {'nDCG@10':>8} {'Rec@10':>8} {'Rec@100':>9} "
              f"{'MRR@10':>8} {'ms/q':>7} {'idx ms':>9}")
        print("-" * 78)
        for label, rank_fn, index_ms in methods:
            m = evaluate(rank_fn, queries, qrels)
            print(f"{label:22} {m['ndcg@10']:7.1f}% {m['recall@10']:7.1f}% "
                  f"{m['recall@100']:8.1f}% {m['mrr@10']:7.1f}% "
                  f"{m['ms/q']:6.2f} {index_ms:8.0f}")
        print()
        print("  Compare against the BEIR leaderboard numbers in Thakur et al.")
        print("  2021 (arXiv:2104.08663) for these datasets before reading the")
        print("  absolute values as good or bad.")


if __name__ == "__main__":
    main()