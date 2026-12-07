"""
Optional NLI rescue layer: a tiny local cross-encoder that judges whether a
passage *entails* a claim, used only where the deterministic lexical gate
fails.

The lexical licensing gate is deliberately fail-closed: a genuine paraphrase
whose word the synonym list does not know is refused. For non-salient words
the salience gate already tolerates that; for proper nouns and numbers it
does not, and some of those refusals are legitimate paraphrases ('follows'
vs 'came after' under a re-wording of an entity mention). This layer adds a
semantic second opinion ONLY on refusal: a claim the lexical gate refused is
re-judged as premise -> hypothesis by a small NLI cross-encoder. If the
evidence passage entails the claim, the refusal is lifted.

Boundaries (deliberate):
- Numbers are never rescued here. A different number is a different fact,
  not a paraphrase; the deterministic canonical comparison stays the last
  word on quantities.
- The model is only ever a *rescuer*, never an accuser: it can lift a
  refusal, it cannot create one. False refusals can shrink, false
  acceptances appear only if the model wrongly entailed a fabricated claim,
  which the entailment threshold guards.
- Requires the optional ``sentence-transformers`` extra (``pip install
  structurerag[nli]``). Without it, constructing this class raises
  ImportError; the verifier itself works unchanged with ``nli=None``.

The model runs locally, in eval mode, with no sampling: same inputs, same
probabilities, every time. Determinism is preserved in the sense the library
promises - the *decision rule* stays a fixed threshold over fixed numbers -
but the library remains fully reproducible without this layer installed.

Measured verdict (2026-12-07, RAGTruth test split, 1435 refused-claim pairs,
benchmarks/nli_probe.py): this layer does NOT improve hallucination detection
on that benchmark. Three tiny checkpoints - nli-deberta-v3-xsmall,
nli-deberta-v3-small, nli-MiniLM2-L6-H768 - assign gold-hallucinated refusals
a median P(entailment) of 0.96-0.99, statistically the same as clean
refusals. A hallucinated sentence is usually a near-copy of a real one with
one unsupported insertion, and NLI models score the overlap, not the gap.
Enabling the rescue on the first 300 samples moved claim-level F1 from 40.2
(baseline) to 30.8. Keep it off for hallucination detection; the interface
stays for cases where refusals are paraphrase-shaped rather than
insertion-shaped.
"""

from __future__ import annotations

from typing import Sequence, Tuple

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"

# Label order for the standard cross-encoder NLI heads.
_ENTAILMENT = 2


class NLIRater:
    """P(hypothesis | premise) from a local NLI cross-encoder.

    Args:
        model_name: Any ``cross-encoder`` NLI checkpoint. Default is
            DeBERTa-v3-xsmall (22M parameters, ~90 MB) - small enough to run
            on any CPU, accurate enough to separate paraphrase from
            fabrication.
        entail_threshold: Entailment probability at or above which a refused
            claim counts as paraphrased rather than fabricated. 0.85 keeps
            the rescuer conservative; see benchmarks/ragtruth.py for the
            measured trade-off.
        device: Torch device string. Default is CPU (the library has no GPU
            requirement anywhere).
    """

    def __init__(self, model_name: str = DEFAULT_NLI_MODEL,
                 entail_threshold: float = 0.85,
                 device: str = "cpu"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - environment guard
            raise ImportError(
                "NLIRater needs the optional 'nli' extra: "
                "pip install structurerag[nli]"
            ) from exc
        self.model_name = model_name
        self.entail_threshold = float(entail_threshold)
        self.model = CrossEncoder(model_name, device=device)
        self._cache: dict = {}

    def entailment_probability(self, premise: str, hypothesis: str) -> float:
        """P(entailment) of ``premise`` => ``hypothesis``, cached."""
        key = (premise, hypothesis)
        if key not in self._cache:
            scores = self.model.predict([(premise, hypothesis)])
            self._cache[key] = float(scores[0][_ENTAILMENT])
        return self._cache[key]

    def best_entailment(self, hypothesis: str,
                        premises: Sequence[str]) -> Tuple[float, str]:
        """Best P(entailment) of ``hypothesis`` against any ``premise``.

        Premises are scored in one batch (deterministic order) and the best
        premise is returned with its probability, so a fact stated once in a
        long corpus is found without pooling: entailment is judged per
        passage, like every other check in this library.
        """
        premises = [p for p in premises if p and p.strip()]
        if not premises:
            return 0.0, ""
        uncached = [p for p in premises if (p, hypothesis) not in self._cache]
        if uncached:
            pairs = [(p, hypothesis) for p in uncached]
            scores = self.model.predict(pairs)
            for premise, score in zip(uncached, scores):
                self._cache[(premise, hypothesis)] = float(score[_ENTAILMENT])
        best_premise = max(
            premises, key=lambda p: (self._cache[(p, hypothesis)], p))
        return self._cache[(best_premise, hypothesis)], best_premise

    def rescues(self, hypothesis: str, premises: Sequence[str]) -> bool:
        """True when some premise entails ``hypothesis`` strongly enough."""
        probability, _ = self.best_entailment(hypothesis, premises)
        return probability >= self.entail_threshold

    def load_cache(self, path: str) -> int:
        """Load a previously dumped probability cache. Returns entries added.

        Benchmark loops re-run the same claims against the same sources; a
        persisted cache turns a second pass (different threshold, different
        report) into pure dictionary lookups.
        """
        import json
        import os
        if not os.path.exists(path):
            return 0
        with open(path, encoding="utf-8") as f:
            entries = json.load(f)
        known = set(self._cache)
        for premise, hypothesis, probability in entries:
            self._cache.setdefault((premise, hypothesis), float(probability))
        return len(self._cache) - len(known)

    def dump_cache(self, path: str) -> int:
        """Write every (premise, hypothesis) -> P(entailment) seen so far."""
        import json
        entries = [[p, h, v] for (p, h), v in self._cache.items()]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(entries, f)
        return len(entries)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (f"NLIRater(model={self.model_name!r}, "
                f"threshold={self.entail_threshold})")
