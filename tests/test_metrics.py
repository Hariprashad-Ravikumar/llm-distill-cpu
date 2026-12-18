import numpy as np
import pytest

from distill.metrics import (
    binary_prf,
    class_agreement,
    latency_summary,
    macro_f1,
    score_report,
    to_classes,
)


def test_to_classes_rounds_and_clips():
    assert to_classes([-0.7, 0.49, 0.5, 2.6, 4.4, 7.0]).tolist() == [0, 0, 0, 3, 4, 5]


def test_binary_prf_known_values():
    y = np.array([1, 1, 0, 0, 1], dtype=bool)
    p = np.array([1, 0, 1, 0, 1], dtype=bool)
    precision, recall, f1 = binary_prf(y, p)
    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(2 / 3)
    assert f1 == pytest.approx(2 / 3)


def test_binary_prf_no_positives_is_zero_not_nan():
    assert binary_prf(np.zeros(4, bool), np.zeros(4, bool)) == (0.0, 0.0, 0.0)


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 500)
    p = np.where(rng.random(500) < 0.6, y, rng.integers(0, 6, 500))
    assert macro_f1(y, p) == pytest.approx(f1_score(y, p, average="macro"))


def test_score_report_perfect_student():
    labels = [0, 1, 2, 3, 4, 5, 3]
    rep = score_report(labels, [0.1, 1.2, 1.9, 3.0, 4.4, 5.3, 2.6])
    assert rep["binary_f1"] == 1.0
    assert rep["accuracy_6class"] == 1.0
    assert rep["within_1_accuracy"] == 1.0
    assert rep["n"] == 7


def test_score_report_threshold_boundary():
    # np.rint rounds half to even, so 2.5 -> 2 (not kept) and 3 is missed
    rep = score_report([3, 2], [2.5, 2.4])
    assert rep["binary_recall"] == 0.0


def test_score_report_rejects_bad_input():
    with pytest.raises(ValueError):
        score_report([1, 2], [1.0])
    with pytest.raises(ValueError):
        score_report([], [])


def test_class_agreement():
    assert class_agreement([0.1, 2.9, 4.6], [0.4, 3.2, 3.6]) == pytest.approx(2 / 3)


def test_latency_summary():
    s = latency_summary(list(range(1, 101)))
    assert s["p50_ms"] == pytest.approx(50.5)
    assert s["p95_ms"] == pytest.approx(95.05)
    assert s["mean_ms"] == pytest.approx(50.5)
    with pytest.raises(ValueError):
        latency_summary([])
