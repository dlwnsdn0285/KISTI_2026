import pytest

from ccf.metrics import binary_scores, fleiss_kappa, grounding_summary, pairwise_agreement


def test_grounding_rate_counts_only_evaluated_pairs():
    rows = [
        {"status": "evaluated", "label": "supported"},
        {"status": "evaluated", "label": "unsupported"},
        {"status": "evaluated", "label": "supported"},
        {"status": "no_fulltext", "label": None},
    ]
    summary = grounding_summary(rows)
    assert summary["evaluated_pairs"] == 3 and summary["supported_pairs"] == 2
    assert summary["evidence_grounding_rate"] == pytest.approx(66.67)


def test_binary_scores():
    gold = ["supported", "supported", "unsupported", "unsupported"]
    pred = ["supported", "unsupported", "supported", "unsupported"]
    scores = binary_scores(gold, pred)
    assert scores["accuracy"] == 0.5
    assert scores["support_precision"] == 0.5
    assert scores["false_support_rate"] == 0.5
    assert scores["macro_f1"] == 0.5
    assert scores["cohen_kappa"] == pytest.approx(0.0)


def test_agreement():
    ratings = [["supported"] * 3, ["supported", "supported", "unsupported"], ["unsupported"] * 3]
    assert pairwise_agreement(ratings) == pytest.approx((1 + 1 / 3 + 1) / 3)
    assert fleiss_kappa(ratings) == pytest.approx(0.55)  # (7/9 - 41/81) / (1 - 41/81)
