"""Character-level scoring for segmented ISL fingerspelling, using only Python."""

from collections.abc import Sequence
from statistics import fmean


def score(reference: str, prediction: str) -> dict:
    """Use lowercase text, retaining all whitespace and unexpected characters.

    At each equal-cost cell, prefer the diagonal (match or substitution), then
    deletion, then insertion. Distances are from reference to prediction.
    Empty predictions are valid. Empty references have undefined CER.
    """
    if not isinstance(reference, str) or not isinstance(prediction, str):
        raise TypeError("Expected two transcripts")
    if not reference:
        raise ValueError("CER requires a nonempty reference")
    if max(len(reference), len(prediction)) > 1024:
        raise ValueError("Transcript exceeds the evaluation limit")
    ref, hyp = reference.lower(), prediction.lower()

    # Each rolling cell holds (distance, substitutions, deletions, insertions).
    previous = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, src in enumerate(ref, start=1):
        row = [(i, 0, i, 0)]
        for j, dst in enumerate(hyp, start=1):
            cost, sub, delete, insert = previous[j - 1]
            change = int(src != dst)
            best = (cost + change, sub + change, delete, insert)
            cost, sub, delete, insert = previous[j]
            if cost + 1 < best[0]:
                best = (cost + 1, sub, delete + 1, insert)
            cost, sub, delete, insert = row[-1]
            if cost + 1 < best[0]:
                best = (cost + 1, sub, delete, insert + 1)
            row.append(best)
        previous = row
    distance, subs, deletions, insertions = previous[-1]
    return {
        "reference_raw": reference, "prediction_raw": prediction,
        "reference_normalized": ref, "prediction_normalized": hyp,
        "reference_chars": len(ref), "substitutions": subs, "deletions": deletions,
        "insertions": insertions, "distance": distance, "exact_match": ref == hyp,
        "cer": distance / len(ref),
    }


def aggregate(scores: Sequence[dict]) -> dict:
    """Aggregate scored clips only. Report failed evaluations separately."""
    totals = {
        key: sum(item[key] for item in scores)
        for key in ("reference_chars", "substitutions", "deletions", "insertions", "distance")
    }
    return {
        "scored": len(scores), "exact_matches": sum(s["exact_match"] for s in scores),
        **totals,
        "corpus_cer": totals["distance"] / totals["reference_chars"] if scores else None,
        "macro_cer": fmean(s["cer"] for s in scores) if scores else None,
    }
