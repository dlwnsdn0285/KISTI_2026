"""Evidence grounding rate and agreement metrics (report Tables 13 and 14)."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Optional

POSITIVE = "supported"


def grounding_summary(rows: list[dict]) -> dict:
    """Evidence Grounding Rate = supported pairs / evaluable pairs x 100.

    Only pairs whose reference is linked and whose full text was obtained ('evaluated') count;
    unlinked citations and references without full text are not in the denominator.
    """
    evaluated = [row for row in rows if row.get("status") == "evaluated"]
    supported = sum(row.get("label") == POSITIVE for row in evaluated)
    return {
        "pairs": len(rows),
        "status_counts": dict(sorted(Counter(row.get("status") for row in rows).items())),
        "evaluated_pairs": len(evaluated),
        "supported_pairs": supported,
        "unsupported_pairs": len(evaluated) - supported,
        "evidence_grounding_rate": round(100 * supported / len(evaluated), 2) if evaluated else None,
    }


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    return numerator / denominator if denominator else None


def binary_scores(gold: list[str], pred: list[str]) -> dict:
    """Support precision, false support rate, accuracy, macro-F1 and Cohen's kappa."""
    pairs = list(zip(gold, pred))
    tp = sum(g == POSITIVE and p == POSITIVE for g, p in pairs)
    fp = sum(g != POSITIVE and p == POSITIVE for g, p in pairs)
    fn = sum(g == POSITIVE and p != POSITIVE for g, p in pairs)
    tn = sum(g != POSITIVE and p != POSITIVE for g, p in pairs)
    n = len(pairs)

    def f1(precision, recall):
        return 2 * precision * recall / (precision + recall) if precision and recall else 0.0

    f1_pos = f1(_ratio(tp, tp + fp), _ratio(tp, tp + fn))
    f1_neg = f1(_ratio(tn, tn + fn), _ratio(tn, tn + fp))
    accuracy = _ratio(tp + tn, n)
    expected = _ratio((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp), n * n)
    kappa = (accuracy - expected) / (1 - expected) if n and expected is not None and expected < 1 else None
    return {
        "n": n,
        "support_precision": _ratio(tp, tp + fp),
        "false_support_rate": _ratio(fp, fp + tn),
        "accuracy": accuracy,
        "macro_f1": (f1_pos + f1_neg) / 2 if n else None,
        "cohen_kappa": kappa,
    }


def pairwise_agreement(ratings: list[list[str]]) -> float:
    """Mean share of annotator pairs that gave the same label (one list of labels per item)."""
    shares = [sum(a == b for a, b in combinations(item, 2)) / len(list(combinations(item, 2)))
              for item in ratings if len(item) > 1]
    return sum(shares) / len(shares)


def fleiss_kappa(ratings: list[list[str]]) -> float:
    """Fleiss' kappa; every item must have the same number of annotators."""
    k = len(ratings[0])
    if k < 2 or any(len(item) != k for item in ratings):
        raise ValueError("Fleiss' kappa needs the same number (>= 2) of labels per item")
    categories = sorted({label for item in ratings for label in item})
    counts = [Counter(item) for item in ratings]
    n_items = len(ratings)
    p_bar = sum((sum(c[j] ** 2 for j in categories) - k) / (k * (k - 1)) for c in counts) / n_items
    p_e = sum((sum(c[j] for c in counts) / (n_items * k)) ** 2 for j in categories)
    return (p_bar - p_e) / (1 - p_e)
