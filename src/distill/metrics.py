"""Metrics comparing student scores with the teacher's (LLM) labels.

The teacher gives an integer score 0..5. Students predict a real-valued score,
which we round and clip to 0..5 for class metrics, exactly as the FineWeb-Edu
classifier does. The decision that matters downstream is binary: keep a
document when its score is >= 3.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .config import EDU_THRESHOLD, NUM_CLASSES


def to_classes(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    """Round real-valued scores to the nearest class and clip to 0..5."""
    arr = np.asarray(scores, dtype=float)
    return np.clip(np.rint(arr), 0, NUM_CLASSES - 1).astype(int)


def binary_prf(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Precision, recall and F1 for boolean arrays (positive = True)."""
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = NUM_CLASSES) -> float:
    """Unweighted mean F1 over classes that appear in y_true or y_pred."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1s = []
    for c in range(n_classes):
        if not (np.any(y_true == c) or np.any(y_pred == c)):
            continue
        f1s.append(binary_prf(y_true == c, y_pred == c)[2])
    return float(np.mean(f1s)) if f1s else 0.0


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation (average ranks for ties)."""
    from scipy.stats import spearmanr

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.all(a == a[0]) or np.all(b == b[0]):
        return 0.0
    return float(spearmanr(a, b).statistic)


def score_report(
    labels: Sequence[int], scores: Sequence[float], threshold: int = EDU_THRESHOLD
) -> dict[str, float]:
    """All accuracy metrics for one student against the teacher labels."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape:
        raise ValueError(f"shape mismatch: labels {y.shape} vs scores {s.shape}")
    if y.size == 0:
        raise ValueError("empty input")
    cls = to_classes(s)
    p, r, f1 = binary_prf(y >= threshold, cls >= threshold)
    return {
        "n": int(y.size),
        "binary_f1": f1,
        "binary_precision": p,
        "binary_recall": r,
        "accuracy_6class": float(np.mean(cls == y)),
        "macro_f1_6class": macro_f1(y, cls),
        "within_1_accuracy": float(np.mean(np.abs(cls - y) <= 1)),
        "mae": float(np.mean(np.abs(s - y))),
        "spearman": spearman(s, y),
    }


def class_agreement(scores_a: Sequence[float], scores_b: Sequence[float]) -> float:
    """Share of documents where two students land in the same 0..5 class."""
    return float(np.mean(to_classes(scores_a) == to_classes(scores_b)))


def latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
    """p50/p95/p99/mean of per-request latencies in milliseconds."""
    arr = np.asarray(latencies_ms, dtype=float)
    if arr.size == 0:
        raise ValueError("no latencies")
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(arr.mean()),
    }
