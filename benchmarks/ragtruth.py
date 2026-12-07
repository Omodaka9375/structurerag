"""
Span-level hallucination detection on RAGTruth (zero-shot, CPU, no model).

Protocol mirrors LettuceDetect (arXiv 2502.17125): index the source passage(s)
of each test sample, verify every response sentence against it, and map the
refused spans back to response character offsets. A predicted span counts as
true positive when it overlaps any gold hallucination span; precision, recall
and F1 are computed over the whole split. LettuceDetect-Large reports F1 79.2
on this protocol.

Data (not in git, ~21 MB): download from
https://github.com/ParticleMedia/RAGTruth (dataset/response.jsonl and
dataset/source_info.jsonl) into benchmarks/data/.

Usage:
    python benchmarks/ragtruth.py                  # full test split
    python benchmarks/ragtruth.py --limit 100      # quick pass
    python benchmarks/ragtruth.py --split train
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from time import perf_counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from structurerag import StructureRAG  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def source_to_text(source_info):
    """Flatten a source to text. QA sources are Yelp records (dicts of
    name/address/hours/...); summaries are plain strings."""
    if isinstance(source_info, str):
        return source_info
    parts = []

    def emit(prefix, value):
        if isinstance(value, dict):
            for key, item in value.items():
                emit(f"{prefix} {key}".strip(), item)
        elif isinstance(value, list):
            for item in value:
                emit(prefix, item)
        else:
            parts.append(f"{prefix}: {value}")

    emit("", source_info)
    return ". ".join(parts) + "."


def predicted_spans(rag, response):
    """Refused regions of `response` in response coordinates."""
    spans = []
    for result in rag.verifier.verify_text_against_corpus(response, "sentence"):
        # Claim offsets are cursor-correct; spans are claim-relative.
        for span in result.spans:
            if not span.grounded:
                spans.append((result.claim_start_pos + span.start,
                              result.claim_start_pos + span.end))
    return merge(spans)


def merge(spans):
    """Merge overlapping/adjacent spans so one hallucination is one region."""
    if not spans:
        return []
    spans = sorted(spans)
    out = [list(spans[0])]
    for start, end in spans[1:]:
        if start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [tuple(s) for s in out]


def overlaps(a_start, a_end, b_start, b_end):
    return a_start < b_end and b_start < a_end


def match(gold, pred):
    """(tp, fp, fn) under overlap matching, the LettuceDetect protocol."""
    tp = 0
    for g_start, g_end in gold:
        if any(overlaps(g_start, g_end, p_start, p_end)
               for p_start, p_end in pred):
            tp += 1
    fn = len(gold) - tp
    fp = sum(1 for p_start, p_end in pred
             if not any(overlaps(p_start, p_end, g_start, g_end)
                        for g_start, g_end in gold))
    return tp, fp, fn


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return precision, recall, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--task", default=None,
                        help="filter by task_type, e.g. QA, Summary")
    args = parser.parse_args()

    sources = {s["source_id"]: s
               for s in load_jsonl(os.path.join(DATA_DIR, "source_info.jsonl"))}
    responses = load_jsonl(os.path.join(DATA_DIR, "response.jsonl"))
    samples = [r for r in responses if r["split"] == args.split]
    if args.task:
        samples = [s for s in samples
                   if sources[s["source_id"]]["task_type"] == args.task]
    if args.limit:
        samples = samples[:args.limit]

    counts = defaultdict(lambda: [0, 0, 0])  # task -> tp, fp, fn
    claim_tp = claim_fp = claim_tn = claim_fn = 0
    started = perf_counter()

    for i, sample in enumerate(samples):
        rag = StructureRAG()
        source = sources[sample["source_id"]]
        rag.add_document(source_to_text(source["source_info"]),
                         title=f"source_{sample['source_id']}")
        pred = predicted_spans(rag, sample["response"])
        gold = [(l["start"], l["end"]) for l in sample["labels"]]

        task = source["task_type"]
        tp, fp, fn = match(gold, pred)
        counts[task][0] += tp
        counts[task][1] += fp
        counts[task][2] += fn
        counts["ALL"][0] += tp
        counts["ALL"][1] += fp
        counts["ALL"][2] += fn

        # Claim level: a sentence is "hallucinated" iff it carries gold spans
        # (predicted: any ungrounded span).
        has_gold = bool(gold)
        has_pred = bool(pred)
        if has_gold and has_pred:
            claim_tp += 1
        elif has_gold:
            claim_fn += 1
        elif has_pred:
            claim_fp += 1
        else:
            claim_tn += 1

        if (i + 1) % 100 == 0:
            rate = (i + 1) / (perf_counter() - started)
            print(f"  {i + 1}/{len(samples)} ({rate:.0f} samples/s)",
                  flush=True)

    print(f"\nRAGTruth {args.split}"
          f"{f' / {args.task}' if args.task else ''} "
          f"({len(samples)} samples, {perf_counter() - started:.0f}s)\n")
    print(f"{'task':<12} {'prec':>7} {'rec':>7} {'F1':>7} {'tp':>6} {'fp':>6} {'fn':>6}")
    for task in list(counts) + ([] if "ALL" in counts else ["ALL"]):
        if task not in counts:
            continue
        tp, fp, fn = counts[task]
        p, r, f1 = prf(tp, fp, fn)
        print(f"{task:<12} {p * 100:6.1f}% {r * 100:6.1f}% {f1 * 100:6.1f}% "
              f"{tp:>6} {fp:>6} {fn:>6}")

    cp, cr, cf1 = prf(claim_tp, claim_fp, claim_fn)
    print(f"\nclaim-level: prec {cp * 100:.1f}% rec {cr * 100:.1f}% "
          f"F1 {cf1 * 100:.1f}%  (tp {claim_tp} fp {claim_fp} "
          f"tn {claim_tn} fn {claim_fn})")
    print("reference: LettuceDetect-Large span-level F1 79.2 (arXiv 2502.17125)")


if __name__ == "__main__":
    main()
