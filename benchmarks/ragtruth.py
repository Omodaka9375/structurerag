"""
Span-level hallucination detection on RAGTruth (zero-shot, CPU).

Protocol mirrors LettuceDetect (arXiv 2502.17125): index the source passage(s)
of each test sample, verify every response sentence against it, and map the
refused spans back to response character offsets. A predicted span counts as
true positive when it overlaps any gold hallucination span; precision, recall
and F1 are computed over the whole split. LettuceDetect-Large reports F1 79.2
on this protocol.

Optional NLI rescue layer (--nli): refused claims are re-judged by a tiny
local entailment cross-encoder against the source sentences sharing content
words with the claim; a high entailment probability lifts the refusal.
Numbers are never rescued. --sweep replays claim-level P/R/F1 across
thresholds from one pass; --nli-cache persists probabilities between runs.

Data (not in git, ~21 MB): download from
https://github.com/ParticleMedia/RAGTruth (dataset/response.jsonl and
dataset/source_info.jsonl) into benchmarks/data/.

Usage:
    python benchmarks/ragtruth.py                  # full test split
    python benchmarks/ragtruth.py --limit 100      # quick pass
    python benchmarks/ragtruth.py --split train
    python benchmarks/ragtruth.py --nli --sweep --nli-cache ragtruth_nli_cache.json
    python benchmarks/ragtruth.py --nli --nli-threshold 0.80
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from time import perf_counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from structurerag import StructureRAG, NLIRater  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

SWEEP_THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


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


class RecordingRater(NLIRater):
    """NLIRater that remembers the best entailment probability per claim.

    ``probs`` is cleared once per sample by the benchmark loop, so a claim
    sentence is always paired with probabilities from ITS OWN source.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.probs = {}

    def best_entailment(self, hypothesis, premises):
        probability, best = super().best_entailment(hypothesis, premises)
        self.probs[hypothesis] = probability
        return probability, best


def sample_result(rag, response, rater=None):
    """(merged refused spans, replay rows) for one response.

    The replay rows back the ``--sweep`` threshold table: per claim, whether
    the lexical gate refused terms (rescue or leftover unexplained terms),
    whether numbers were refused (numbers are never rescued), and the best
    entailment probability the rescue layer measured for the claim against
    its own source. Refusal at threshold T replays as: numbers refused, or
    lexical refusal with probability below T - exactly the verifier's rule,
    so the sweep is a re-decision, not an approximation.
    """
    spans = []
    rows = []
    for result in rag.verifier.verify_text_against_corpus(response, "sentence"):
        # Claim offsets are cursor-correct; spans are claim-relative.
        for span in result.spans:
            if not span.grounded:
                spans.append((result.claim_start_pos + span.start,
                              result.claim_start_pos + span.end))
        prob = (rater.probs.get(result.claim_text)
                if rater is not None else None)
        rows.append((result.nli_rescued or bool(result.unexplained_terms),
                     bool(result.unverified_numbers), prob,
                     result.nli_rescued))
    return merge(spans), rows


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
    parser.add_argument("--nli", action="store_true",
                        help="enable the NLI rescue layer (needs the 'nli' extra)")
    parser.add_argument("--nli-threshold", type=float, default=0.85)
    parser.add_argument("--nli-model", default=None,
                        help="override the NLI cross-encoder checkpoint")
    parser.add_argument("--nli-cache", default=None,
                        help="JSON file of cached entailment probabilities "
                             "(loaded at start, dumped at end)")
    parser.add_argument("--sweep", action="store_true",
                        help="after the run, replay claim-level P/R/F1 across "
                             "thresholds (requires --nli; run once)")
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
    sweep_data = []  # (has_gold, rows) for the --sweep replay
    rescued = 0
    started = perf_counter()

    rater = None
    if args.nli:
        kwargs = {"entail_threshold": args.nli_threshold}
        if args.nli_model:
            kwargs["model_name"] = args.nli_model
        rater = RecordingRater(**kwargs)
        if args.nli_cache:
            added = rater.load_cache(args.nli_cache)
            print(f"nli cache: {added} cached probabilities loaded")

    for i, sample in enumerate(samples):
        rag = StructureRAG(nli=rater)
        source = sources[sample["source_id"]]
        rag.add_document(source_to_text(source["source_info"]),
                         title=f"source_{sample['source_id']}")
        pred, rows = sample_result(rag, sample["response"], rater)
        gold = [(l["start"], l["end"]) for l in sample["labels"]]
        if rater is not None:
            sweep_data.append((bool(gold), rows))
            rater.probs.clear()
            rescued += sum(1 for row in rows if row[3])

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
          f"({len(samples)} samples, {perf_counter() - started:.0f}s)"
          f"{f' [nli threshold {args.nli_threshold}, {rescued} claims rescued]' if rater else ''}\n")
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

    if rater is not None and args.nli_cache:
        total = rater.dump_cache(args.nli_cache)
        print(f"nli cache: {total} probabilities written to {args.nli_cache}")

    if args.sweep:
        if rater is None:
            parser.error("--sweep requires --nli")
        print(f"\nclaim-level sweep over the entailment threshold "
              f"(replay of {len(sweep_data)} samples):")
        print(f"{'thresh':>7} {'prec':>7} {'rec':>7} {'F1':>7}")
        for threshold in SWEEP_THRESHOLDS:
            s_tp = s_fp = s_fn = 0
            for has_gold, rows in sweep_data:
                has_pred = any(
                    numbers or (lexical
                                and (prob if prob is not None else 0.0) < threshold)
                    for lexical, numbers, prob, _rescued in rows)
                if has_gold and has_pred:
                    s_tp += 1
                elif has_gold:
                    s_fn += 1
                elif has_pred:
                    s_fp += 1
            p, r, f1 = prf(s_tp, s_fp, s_fn)
            print(f"{threshold:>7.2f} {p * 100:6.1f}% {r * 100:6.1f}% "
                  f"{f1 * 100:6.1f}%")


if __name__ == "__main__":
    main()
