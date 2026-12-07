"""
Does ANY tiny NLI cross-encoder separate paraphrase from fabrication on
RAGTruth refused claims?

Builds the exact (premise, claim) pairs the rescue layer would judge (source
sentences sharing content words with a lexically refused claim), labels each
claim with whether it carries a gold hallucination span, then scores the
pairs with several small NLI checkpoints and reports, per model, how well
entailment probability separates gold-clean from gold-hallucinated refusals.

Usage:
    python benchmarks/nli_probe.py --limit 300
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from structurerag import StructureRAG  # noqa: E402
from benchmarks.ragtruth import (  # noqa: E402
    DATA_DIR, load_jsonl, source_to_text,
)

CANDIDATES = [
    "cross-encoder/nli-deberta-v3-xsmall",
    "cross-encoder/nli-deberta-v3-small",
    "cross-encoder/nli-MiniLM2-L6-H768",
]


def build_pairs(samples, sources, limit):
    """(premise, claim, gold_has_hallucination) for every scored refusal."""
    pairs = []
    seen = set()
    for sample in samples[:limit]:
        rag = StructureRAG()
        source = sources[sample["source_id"]]
        rag.add_document(source_to_text(source["source_info"]),
                         title=f"source_{sample['source_id']}")
        gold_spans = [(l["start"], l["end"]) for l in sample["labels"]]
        evidence = rag.verifier._corpus_evidence()
        for claim in rag.verifier._extract_claims(sample["response"], "sentence"):
            if evidence is None:
                continue
            unexplained, _, best = rag.verifier._best_passage_grounding(
                claim.text, [evidence], salient_only=True)
            if not unexplained:
                continue
            gold = any(claim.start_pos < g_end and g_start < claim.end_pos
                       for g_start, g_end in gold_spans)
            for premise in rag.verifier._nli_premises(
                    claim.text, evidence, best):
                key = (premise, claim.text)
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((premise, claim.text, gold))
    return pairs


def report(name, probs, labels):
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    print(f"\n{name}")
    pos, neg = probs[labels], probs[~labels]
    print(f"  pairs: {len(probs)} (gold-hallucinated {labels.sum()}, "
          f"clean {(~labels).sum()})")
    if not len(pos) or not len(neg):
        print("  degenerate split, skipping")
        return
    print(f"  P(entail) gold-hallucinated: median "
          f"{np.median(pos):.3f}  mean {pos.mean():.3f}")
    print(f"  P(entail) clean:             median "
          f"{np.median(neg):.3f}  mean {neg.mean():.3f}")
    best = (0, None)
    for t in np.arange(0.30, 1.0, 0.05):
        pred = probs < t  # low entailment => hallucinated
        tp = int(((pred) & labels).sum())
        fp = int(((pred) & ~labels).sum())
        fn = int(((~pred) & labels).sum())
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        if f1 > best[0]:
            best = (f1, t, prec, rec)
    if best[1] is not None:
        f1, t, prec, rec = best
        print(f"  best 'prob < t flags hallucination': t={t:.2f} "
              f"P {prec * 100:.1f}% R {rec * 100:.1f}% F1 {f1 * 100:.1f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--out", default="benchmarks/data/nli_probe_pairs.json")
    args = parser.parse_args()

    sources = {s["source_id"]: s
               for s in load_jsonl(os.path.join(DATA_DIR, "source_info.jsonl"))}
    responses = load_jsonl(os.path.join(DATA_DIR, "response.jsonl"))
    samples = [r for r in responses if r["split"] == "test"]

    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            pairs = [tuple(p) for p in json.load(f)]
        print(f"{len(pairs)} pairs loaded from {args.out}")
    else:
        pairs = build_pairs(samples, sources, args.limit)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(pairs, f)
        print(f"{len(pairs)} pairs written to {args.out}")

    premises = [p for p, _, _ in pairs]
    hypotheses = [h for _, h, _ in pairs]
    labels = [g for _, _, g in pairs]

    from sentence_transformers import CrossEncoder
    for model_name in CANDIDATES:
        model = CrossEncoder(model_name, device="cpu")
        scores = model.predict(list(zip(premises, hypotheses)))
        e = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs = (e / e.sum(axis=1, keepdims=True))[:, 2]
        report(model_name, probs, labels)


if __name__ == "__main__":
    main()
