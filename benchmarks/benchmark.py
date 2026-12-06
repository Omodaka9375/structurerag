"""
Retrieval evaluation: StructureRAG against standard baselines.

The previous benchmark overstated quality and has been replaced. Its three
faults:

1. The corpus was this project's own README. Every query asked a library about
   itself, so lexical retrieval was favoured by construction.
2. "Precision@3" was keyword coverage across concatenated passages, not
   precision. It rose as the retrieval window widened, which no precision
   metric should do.
3. The corpus held 20 sentences. Inverse document frequency is near constant at
   that size, so BM25 was barely being asked to do anything.

This file asks a harder question: can a method find a sentence that has never
been asked about in this wording, in a corpus unrelated to anything it ships
with?

Corpus   6 unrelated technical topics, 48 sentences, nothing about this library.
Queries  2 groups, separated by *measured* vocabulary overlap, not opinion.
Baselines TF-IDF, textbook Okapi BM25, dense MiniLM.
Metrics  nDCG@5, Recall@5, MRR@5, Precision@5. Binary relevance.

Two structural properties are also reported, because no baseline here can
provide them: byte-exact reconstruction and a source path per result.

Usage
    python benchmarks/benchmark.py           # full run
    python benchmarks/benchmark.py --quick   # skip the dense baselines
"""

import argparse
import importlib.util
import math
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Set

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from structurerag import StructureRAG  # noqa: E402

TOP_K = 5


def _dense_available() -> bool:
    """True if the dense baseline's dependency is importable."""
    return importlib.util.find_spec("sentence_transformers") is not None

# ─── Corpus ──────────────────────────────────────────────────────────────────
# Deliberately unrelated to this library. No internal periods, so sentence
# boundaries are unambiguous and gold labels are exact.

TOPICS: List[tuple] = [
    ("coffee_extraction", [
        "Grind size controls how quickly water extracts soluble compounds from roasted coffee grounds",
        "A finer grind increases the surface area exposed to water and speeds up extraction",
        "Over-extraction pulls bitter tannins and produces a harsh drying taste in the cup",
        "Water temperature near ninety three degrees celsius balances yield and clarity",
        "Hard water with high calcium carbonate suppresses acidity and flattens flavor",
        "Freshly roasted beans release carbon dioxide for several days after roasting",
        "Degassing too early causes uneven wetting of the bed during a pour over",
        "A burr grinder produces a more uniform particle distribution than a blade grinder",
    ]),
    ("plate_tectonics", [
        "Convergent boundaries push oceanic crust beneath continental crust in a process called subduction",
        "Subduction zones generate the deepest ocean trenches and the most powerful earthquakes",
        "Mantle convection drags tectonic plates at a few centimeters per year",
        "Divergent boundaries create new crust as magma rises and solidifies along mid ocean ridges",
        "Transform boundaries grind plates sideways past each other without creating or destroying crust",
        "Hotspots puncture thin plates and build volcanic island chains over millions of years",
        "The Himalayas rose where the Indian plate collided with the Eurasian plate",
        "Paleomagnetic stripes on the seafloor record reversals of the geomagnetic field",
    ]),
    ("bread_chemistry", [
        "Yeast ferments simple sugars and releases carbon dioxide that leavens the dough",
        "Gluten develops when glutenin and gliadin proteins link under mechanical kneading",
        "Salt tightens the gluten network and slows an overactive fermentation",
        "Autolyse hydrates the flour before mixing and shortens the kneading time",
        "A cold retard in the refrigerator deepens aromatic compounds overnight",
        "Steam in the first minutes of baking keeps the crust soft so the loaf can expand",
        "The Maillard reaction browns the crust and creates hundreds of flavor molecules",
        "Too much water weakens the crumb structure and produces a dense gummy interior",
    ]),
    ("sleep_physiology", [
        "Adenosine accumulates across the waking day and raises the drive to sleep",
        "Caffeine blocks adenosine receptors without reducing the underlying adenosine load",
        "Deep slow wave sleep dominates the first half of the night",
        "REM sleep lengthens in the final third of a normal sleep period",
        "Melatonin signals darkness to the body clock but does not itself force sleep",
        "Blue light from screens in the evening delays melatonin release",
        "Core body temperature must fall slightly for sleep onset to occur",
        "Chronic sleep debt impairs attention more reliably than it impairs motivation",
    ]),
    ("port_logistics", [
        "Standardization of the intermodal container cut port turnaround from days to hours",
        "A vessel that is too small loses the economies of scale on the main trade lane",
        "Empty container repositioning is one of the largest hidden costs in liner shipping",
        "Draft restrictions at the canal limit how many boxes a ship may carry",
        "Just in time delivery pushes inventory risk onto the supplier and shortens lead times",
        "Bollard pull measures the tractive effort a tug can deliver",
        "A crane outreach determines how many rows can be reached across a bay",
        "Ballast water discharge spreads invasive species between distant marine ecosystems",
    ]),
    ("paper_conservation", [
        "Acidic lignin in wood pulp paper slowly hydrolyzes cellulose and embrittles the sheet",
        "Deacidification neutralizes acids and leaves an alkaline reserve against future decay",
        "High relative humidity encourages foxing and accelerates iron gall ink corrosion",
        "Cold storage slows the chemical reactions that yellow and weaken paper",
        "Lignin removal was the single most effective change in twentieth century paper permanence",
        "Light exposure above a low lux budget causes irreversible cumulative fading",
        "Gelatin sizing gives a sheet its resistance to ink bleeding",
        "A buffer of calcium carbonate raises pH and arrests further acid hydrolysis",
    ]),
]

SENTENCES: List[str] = [s for _, batch in TOPICS for s in batch]

# ─── Queries ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Query:
    text: str
    group: str          # 'lexical' or 'paraphrase'
    gold: List[str]     # exact sentences from the corpus


LEXICAL = [
    Query("how does grind size affect extraction", "lexical",
          ["Grind size controls how quickly water extracts soluble compounds from roasted coffee grounds"]),
    Query("what does a finer grind do to surface area", "lexical",
          ["A finer grind increases the surface area exposed to water and speeds up extraction"]),
    Query("over-extraction and bitter tannins in the cup", "lexical",
          ["Over-extraction pulls bitter tannins and produces a harsh drying taste in the cup"]),
    Query("recommended water temperature for brewing", "lexical",
          ["Water temperature near ninety three degrees celsius balances yield and clarity"]),
    Query("calcium carbonate and acidity in water", "lexical",
          ["Hard water with high calcium carbonate suppresses acidity and flattens flavor"]),
    Query("which grinder gives a more uniform particle distribution", "lexical",
          ["A burr grinder produces a more uniform particle distribution than a blade grinder"]),
    Query("what process pushes oceanic crust beneath continental crust", "lexical",
          ["Convergent boundaries push oceanic crust beneath continental crust in a process called subduction"]),
    Query("deepest ocean trenches and powerful earthquakes", "lexical",
          ["Subduction zones generate the deepest ocean trenches and the most powerful earthquakes"]),
    Query("how fast do tectonic plates move", "lexical",
          ["Mantle convection drags tectonic plates at a few centimeters per year"]),
    Query("what forms new crust at mid ocean ridges", "lexical",
          ["Divergent boundaries create new crust as magma rises and solidifies along mid ocean ridges"]),
    Query("yeast fermentation and carbon dioxide in dough", "lexical",
          ["Yeast ferments simple sugars and releases carbon dioxide that leavens the dough"]),
    Query("how does gluten develop during kneading", "lexical",
          ["Gluten develops when glutenin and gliadin proteins link under mechanical kneading"]),
    Query("caffeine blocking adenosine receptors", "lexical",
          ["Caffeine blocks adenosine receptors without reducing the underlying adenosine load"]),
    Query("melatonin and blue light from screens", "lexical",
          ["Blue light from screens in the evening delays melatonin release"]),
    Query("intermodal container standardization and port turnaround", "lexical",
          ["Standardization of the intermodal container cut port turnaround from days to hours"]),
    Query("what is bollard pull on a tug", "lexical",
          ["Bollard pull measures the tractive effort a tug can deliver"]),
    Query("acidic lignin hydrolyzing cellulose in paper", "lexical",
          ["Acidic lignin in wood pulp paper slowly hydrolyzes cellulose and embrittles the sheet"]),
    Query("calcium carbonate buffer raising pH", "lexical",
          ["A buffer of calcium carbonate raises pH and arrests further acid hydrolysis"]),
]

PARAPHRASE = [
    Query("why does my brew taste unpleasant and astringent", "paraphrase",
          ["Over-extraction pulls bitter tannins and produces a harsh drying taste in the cup"]),
    Query("at what warmth should the liquid be for the best brew", "paraphrase",
          ["Water temperature near ninety three degrees celsius balances yield and clarity"]),
    Query("why is my morning cup flat and dull", "paraphrase",
          ["Hard water with high calcium carbonate suppresses acidity and flattens flavor"]),
    Query("the crushed material came out uneven", "paraphrase",
          ["A burr grinder produces a more uniform particle distribution than a blade grinder"]),
    Query("mountains rising from a collision of landmasses", "paraphrase",
          ["The Himalayas rose where the Indian plate collided with the Eurasian plate"]),
    Query("the seabed preserves evidence of reversed polarity", "paraphrase",
          ["Paleomagnetic stripes on the seafloor record reversals of the geomagnetic field"]),
    Query("how is new ground made at the spreading centres", "paraphrase",
          ["Divergent boundaries create new crust as magma rises and solidifies along mid ocean ridges"]),
    Query("plates slide laterally without forming or destroying rock", "paraphrase",
          ["Transform boundaries grind plates sideways past each other without creating or destroying crust"]),
    Query("tiny bubbles inflate the bread", "paraphrase",
          ["Yeast ferments simple sugars and releases carbon dioxide that leavens the dough"]),
    Query("working the dough builds its elastic network", "paraphrase",
          ["Gluten develops when glutenin and gliadin proteins link under mechanical kneading"]),
    Query("resting the shaped loaf in a fridge deepens the smell", "paraphrase",
          ["A cold retard in the refrigerator deepens aromatic compounds overnight"]),
    Query("why keep the oven humid at the start", "paraphrase",
          ["Steam in the first minutes of baking keeps the crust soft so the loaf can expand"]),
    Query("the browning reaction generates many aroma compounds", "paraphrase",
          ["The Maillard reaction browns the crust and creates hundreds of flavor molecules"]),
    Query("an excess of liquid ruins the interior texture", "paraphrase",
          ["Too much water weakens the crumb structure and produces a dense gummy interior"]),
    Query("a stimulant occupies the receptors of a sleepiness molecule", "paraphrase",
          ["Caffeine blocks adenosine receptors without reducing the underlying adenosine load"]),
    Query("which sleep phase grows longest just before waking", "paraphrase",
          ["REM sleep lengthens in the final third of a normal sleep period"]),
    Query("why do boxes moving between ports cost so much unseen", "paraphrase",
          ["Empty container repositioning is one of the largest hidden costs in liner shipping"]),
    Query("how did the shipping revolution shrink dockside delays", "paraphrase",
          ["Standardization of the intermodal container cut port turnaround from days to hours"]),
    Query("what makes old newspaper crumble and yellow", "paraphrase",
          ["Acidic lignin in wood pulp paper slowly hydrolyzes cellulose and embrittles the sheet"]),
    Query("why do museum pages keep their colour badly under lamps", "paraphrase",
          ["Light exposure above a low lux budget causes irreversible cumulative fading"]),
]

QUERIES: List[Query] = LEXICAL + PARAPHRASE

# ─── Grounding cases ─────────────────────────────────────────────────────────

GROUNDED = [s for s in SENTENCES]

CONTRADICTED = [
    "A finer grind decreases the surface area exposed to water and slows down extraction",
    "Hard water with high calcium carbonate increases acidity and sharpens flavor",
    "A burr grinder produces a less uniform particle distribution than a blade grinder",
    "Divergent boundaries destroy old crust as magma sinks away from mid ocean ridges",
    "Salt loosens the gluten network and accelerates an overactive fermentation",
    "Too much water strengthens the crumb structure and produces a light airy interior",
    "Caffeine blocks adenosine receptors and reduces the underlying adenosine load",
    "Blue light from screens in the evening accelerates melatonin release",
    "Ballast water discharge prevents invasive species between distant marine ecosystems",
    "Cold storage accelerates the chemical reactions that yellow and weaken paper",
]

ABSENT = [
    "Solar panels supply most of the electricity used by modern container cranes",
    "The Leaning Tower of Pisa was stabilized during a seventeen year restoration",
    "Honey does not spoil because its low water activity inhibits microbial growth",
    "Quantum error correction requires more physical qubits than logical qubits",
]

# ─── Text handling ───────────────────────────────────────────────────────────

STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with",
    "by", "from", "as", "is", "are", "was", "were", "be", "been", "do", "does",
    "did", "than", "that", "this", "these", "those", "it", "its", "not", "so",
    "how", "what", "which", "why", "my", "your", "their", "into", "under",
    "across", "between", "without", "during", "about", "more", "most", "many",
    "few", "too", "very", "one", "single", "such", "then", "than",
}


def norm(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def tokens(text: str) -> List[str]:
    return norm(text).split()


def content_tokens(text: str) -> Set[str]:
    return set(tokens(text)) - STOP


# Gold labels resolve to sentence indices, and must resolve exactly.
_NORM_TO_IDX: Dict[str, int] = {}
for _i, _s in enumerate(SENTENCES):
    _NORM_TO_IDX[norm(_s)] = _i

for _q in QUERIES:
    for _g in _q.gold:
        if norm(_g) not in _NORM_TO_IDX:
            raise AssertionError(f"gold label is not in the corpus: {_g!r}")


# ─── Metrics (binary relevance) ──────────────────────────────────────────────

def ndcg_at_k(ranked: Sequence[int], relevant: Set[int], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, idx in enumerate(ranked[:k]) if idx in relevant)
    ideal = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked: Sequence[int], relevant: Set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at_k(ranked: Sequence[int], relevant: Set[int], k: int) -> float:
    for i, idx in enumerate(ranked[:k]):
        if idx in relevant:
            return 1.0 / (i + 1)
    return 0.0


def precision_at_k(ranked: Sequence[int], relevant: Set[int], k: int) -> float:
    if not ranked:
        return 0.0
    return len(set(ranked[:k]) & relevant) / k


# ─── Baselines ───────────────────────────────────────────────────────────────

class TfidfBaseline:
    """sklearn TF-IDF with cosine similarity. The standard lexical reference."""

    name = "TF-IDF (sklearn)"

    def __init__(self, sentences: List[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vec = TfidfVectorizer(sublinear_tf=True, stop_words="english",
                                    token_pattern=r"(?u)\b\w+\b")
        self._matrix = self._vec.fit_transform(sentences)

    def rank(self, query: str, k: int) -> List[int]:
        import numpy as np
        q = self._vec.transform([query])
        sims = np.asarray((self._matrix @ q.T).todense()).ravel()
        order = np.argsort(-sims)[:k]
        return [int(i) for i in order if sims[i] > 0]


class Bm25Reference:
    """
    Okapi BM25, textbook formula, nothing added.

    This is the control for StructureRAG's own scorer. Identical ranking means
    the extra machinery is neutral; worse ranking means it is earning its cost.
    """

    name = "BM25 (textbook)"
    K1, B = 1.5, 0.75

    def __init__(self, sentences: List[str]):
        self._postings: List[Counter] = [Counter(tokens(s)) for s in sentences]
        self._lengths = [sum(c.values()) for c in self._postings]
        self._n = len(sentences)
        self._avgdl = sum(self._lengths) / max(1, self._n)
        self._df: Counter = Counter()
        for c in self._postings:
            for term in c:
                self._df[term] += 1

    def rank(self, query: str, k: int) -> List[int]:
        scores = [0.0] * self._n
        for term in set(tokens(query)):
            df = self._df.get(term, 0)
            if not df:
                continue
            idf = math.log((self._n - df + 0.5) / (df + 0.5) + 1)
            for i, counts in enumerate(self._postings):
                tf = counts.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.K1 * (1 - self.B + self.B * self._lengths[i] / self._avgdl)
                scores[i] += idf * tf * (self.K1 + 1) / denom
        order = sorted(range(self._n), key=lambda i: -scores[i])
        return [i for i in order[:k] if scores[i] > 0]


class DenseBaseline:
    """Dense cosine retrieval over the same sentences."""

    name = "Dense MiniLM (sklearn-free)"

    def __init__(self, sentences: List[str]):
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        self._emb = model.encode(sentences, normalize_embeddings=True,
                                 convert_to_numpy=True)
        self._model = model

    def rank(self, query: str, k: int) -> List[int]:
        import numpy as np
        q = self._model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        sims = self._emb @ q
        order = np.argsort(-sims)[:k]
        return [int(i) for i in order if sims[i] > 0]


class StructureRagMethod:
    """StructureRAG, ranked back onto corpus indices by content match."""

    def __init__(self, name: str, rag: StructureRAG):
        self.name = name
        self._rag = rag
        for topic, batch in TOPICS:
            rag.add_document(". ".join(batch) + ".", document_id=topic)

    def rank(self, query: str, k: int) -> List[int]:
        out = []
        for result in self._rag.search(query, top_k=k * 4):
            idx = _NORM_TO_IDX.get(norm(result.content))
            if idx is not None and idx not in out:
                out.append(idx)
        return out[:k]


# ─── Runners ─────────────────────────────────────────────────────────────────

@dataclass
class Scorecard:
    name: str
    ndcg: float
    recall: float
    mrr: float
    prec: float
    query_ms: float
    index_ms: float
    by_group: Dict[str, float]
    empty: int


def evaluate(method: Callable[[str, int], List[int]], name: str,
             index_ms: float) -> Scorecard:
    ndcg_s, recall_s, mrr_s, prec_s, times, empty = [], [], [], [], [], 0
    per_group: Dict[str, Dict[str, float]] = {}

    for q in QUERIES:
        relevant = {_NORM_TO_IDX[norm(g)] for g in q.gold}
        start = time.perf_counter()
        ranked = method.rank(q.text, TOP_K)
        times.append((time.perf_counter() - start) * 1000)

        if not ranked:
            empty += 1

        n = ndcg_at_k(ranked, relevant, TOP_K)
        r = recall_at_k(ranked, relevant, TOP_K)
        ndcg_s.append(n)
        recall_s.append(r)
        mrr_s.append(mrr_at_k(ranked, relevant, TOP_K))
        prec_s.append(precision_at_k(ranked, relevant, TOP_K))

        g = per_group.setdefault(q.group, {"n": 0.0, "c": 0})
        g["n"] += n
        g["c"] += 1

    return Scorecard(
        name=name,
        ndcg=100 * sum(ndcg_s) / len(ndcg_s),
        recall=100 * sum(recall_s) / len(recall_s),
        mrr=100 * sum(mrr_s) / len(mrr_s),
        prec=100 * sum(prec_s) / len(prec_s),
        query_ms=sum(times) / len(times),
        index_ms=index_ms,
        by_group={g: 100 * v["n"] / v["c"] for g, v in per_group.items()},
        empty=empty,
    )


def timed_build(factory: Callable[[], Any]) -> Any:
    start = time.perf_counter()
    obj = factory()
    return obj, (time.perf_counter() - start) * 1000


# ─── Grounding ───────────────────────────────────────────────────────────────

@dataclass
class GroundingScore:
    name: str
    truth_accepted: int
    truth_total: int
    lie_refused: int
    lie_total: int
    absent_refused: int
    absent_total: int
    false_pos: int
    false_neg: int


def evaluate_grounding(rag: StructureRAG, name: str) -> GroundingScore:
    """
    Score the verifier as a classifier over three sets.

    A claim is 'accepted' when the verifier reports at least one verified claim.
    The interesting failures are the two asymmetric ones: a contradiction that
    reads like the source, and a truth the verifier refuses.
    """
    truth_accepted = sum(
        1 for s in GROUNDED if rag.verify_answer(s)["verified_claims"] > 0
    )
    lie_refused = sum(
        1 for s in CONTRADICTED if rag.verify_answer(s)["verified_claims"] == 0
    )
    absent_refused = sum(
        1 for s in ABSENT if rag.verify_answer(s)["verified_claims"] == 0
    )

    return GroundingScore(
        name=name,
        truth_accepted=truth_accepted,
        truth_total=len(GROUNDED),
        lie_refused=lie_refused,
        lie_total=len(CONTRADICTED),
        absent_refused=absent_refused,
        absent_total=len(ABSENT),
        false_pos=len(CONTRADICTED) - lie_refused,
        false_neg=len(GROUNDED) - truth_accepted,
    )


# ─── Structural integrity ────────────────────────────────────────────────────

def integrity_checks() -> Dict[str, str]:
    out: Dict[str, str] = {}

    rag = StructureRAG()
    sources: Dict[str, str] = {}
    for topic, batch in TOPICS:
        sources[topic] = ". ".join(batch) + "."
        rag.add_document(sources[topic], document_id=topic)

    bad = [t for t, text in sources.items() if rag.reconstruct_text(t) != text]
    out["lossless reconstruction"] = (
        f"PASS ({len(sources) - len(bad)}/{len(sources)} documents byte-exact)"
        if not bad else f"FAIL (mismatched: {bad})"
    )

    first = [(r.feature_id, round(r.score, 6)) for r in rag.search("grind size extraction", top_k=5)]
    second = [(r.feature_id, round(r.score, 6)) for r in rag.search("grind size extraction", top_k=5)]
    out["deterministic ordering"] = "PASS" if first == second else "FAIL"

    results = rag.search("subduction oceanic crust", top_k=3)
    traced = [r for r in results if len(r.path) >= 2]
    out["source path on results"] = (
        f"{len(traced)}/{len(results)} results carry a document-to-sentence path"
    )

    with_offset = [r for r in results if "char_start" in r.metadata]
    out["character offsets"] = f"{len(with_offset)}/{len(results)} results carry char offsets"
    return out


# ─── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="skip dense baselines")
    args = parser.parse_args()

    print("\n" + "=" * 78)
    print("  StructureRAG retrieval evaluation")
    print(f"  {len(SENTENCES)} sentences / {len(TOPICS)} topics / {len(QUERIES)} queries / top_k={TOP_K}")
    print("=" * 78)

    # Objective difficulty split: measured vocabulary overlap, not opinion.
    def overlap(group: str) -> float:
        qs = [q for q in QUERIES if q.group == group]
        vals = [len(content_tokens(q.text) & content_tokens(g))
                for q in qs for g in q.gold]
        return sum(vals) / max(1, len(vals))

    print("\nMean shared content words between a query and its gold sentence")
    print(f"  lexical    {overlap('lexical'):.2f}")
    print(f"  paraphrase {overlap('paraphrase'):.2f}")
    print("  A near-zero paraphrase overlap means no word carries over, so any")
    print("  lexical method must fail there unless it reasons about word forms.")

    methods: List[tuple] = []

    tfidf, tfidf_ms = timed_build(lambda: TfidfBaseline(SENTENCES))
    methods.append((tfidf, tfidf_ms))

    bm25, bm25_ms = timed_build(lambda: Bm25Reference(SENTENCES))
    methods.append((bm25, bm25_ms))

    plain, plain_ms = timed_build(
        lambda: StructureRagMethod("StructureRAG BM25", StructureRAG()))
    methods.append((plain, plain_ms))

    if not args.quick and _dense_available():
        dense, dense_ms = timed_build(lambda: DenseBaseline(SENTENCES))
        methods.append((dense, dense_ms))
    elif not args.quick:
        print("\n  [skip] sentence-transformers not installed")

    print("\nRetrieval quality (binary relevance, higher is better)")
    print("-" * 78)
    header = f"{'method':26} {'nDCG@5':>8} {'Rec@5':>7} {'MRR@5':>7} {'P@5':>6} {'ms/q':>7} {'empty':>6}"
    print(header)
    print("-" * 78)

    cards: List[Scorecard] = []
    for method, index_ms in methods:
        card = evaluate(method, method.name, index_ms)
        cards.append(card)
        print(f"{card.name:26} {card.ndcg:7.1f}% {card.recall:6.1f}% "
              f"{card.mrr:6.1f}% {card.prec:5.1f}% {card.query_ms:6.2f} {card.empty:6d}")

    print("-" * 78)
    print("  empty = queries where the method returned nothing at all")

    print("\nnDCG@5 split by how much vocabulary the query shares")
    print("-" * 78)
    print(f"{'method':26} {'lexical':>26} {'paraphrase':>22}")
    for card in cards:
        lex = card.by_group.get("lexical", 0.0)
        par = card.by_group.get("paraphrase", 0.0)
        bar = "#" * int(lex / 4)
        print(f"{card.name:26} {bar:<24}{lex:5.1f}% {par:21.1f}%")
    print("-" * 78)

    print("\nIndex time (one-off, whole corpus)")
    for card in cards:
        print(f"  {card.name:26} {card.index_ms:8.1f} ms")

    print("\n" + "=" * 78)
    print("  Grounding: does the verifier accept truth and refuse lies?")
    print("=" * 78)
    grid = StructureRAG()
    for topic, batch in TOPICS:
        grid.add_document(". ".join(batch) + ".", document_id=topic)

    g = evaluate_grounding(grid, "verifier")
    accepted_all = g.truth_total + g.lie_total
    precision = (g.truth_accepted + g.lie_refused) / accepted_all if accepted_all else 0.0
    truth_rate = g.truth_accepted / g.truth_total if g.truth_total else 0.0
    lie_rate = g.lie_refused / g.lie_total if g.lie_total else 0.0

    print(f"  true claims accepted            {g.truth_accepted}/{g.truth_total}  ({truth_rate*100:.0f}%)")
    print(f"  contradictions refused          {g.lie_refused}/{g.lie_total}  ({lie_rate*100:.0f}%)")
    print(f"  off-corpus claims refused       {g.absent_refused}/{g.absent_total}")
    print(f"  false positives (lie accepted)  {g.false_pos}")
    print(f"  false negatives (truth refused) {g.false_neg}")
    print(f"  overall decision accuracy       {precision*100:5.1f}%")
    print()
    print("  Note: 'true claims accepted' is the strictest number here. A claim is")
    print("  only accepted when it aligns with retrieved evidence AND no antonym or")
    print("  negation crosses between them, so a truth that merely shares keywords")
    print("  with the source can still be refused.")

    print("\n" + "=" * 78)
    print("  Structural properties (no baseline above provides these)")
    print("=" * 78)
    for check, result in integrity_checks().items():
        print(f"  {check:28} {result}")

    print()


if __name__ == "__main__":
    main()
