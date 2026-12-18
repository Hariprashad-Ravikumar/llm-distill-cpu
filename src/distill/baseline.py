"""TF-IDF + ridge regression: the cheapest reasonable student."""

from __future__ import annotations

import argparse
import json
import time

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from .config import RESULTS_DIR, TFIDF_PATH
from .data import load_split
from .metrics import score_report


def build(alpha: float) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.9,
                    max_features=200_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    dtype=__import__("numpy").float32,
                ),
            ),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.3, 1.0, 3.0, 10.0])
    args = ap.parse_args()

    train, val = load_split("train"), load_split("val")
    best = None
    log = []
    for alpha in args.alphas:
        t0 = time.perf_counter()
        pipe = build(alpha).fit(train["text"], train["label"])
        rep = score_report(val["label"], pipe.predict(val["text"]))
        rep.update(alpha=alpha, fit_seconds=time.perf_counter() - t0)
        log.append(rep)
        print(f"alpha={alpha:<5} val binary F1={rep['binary_f1']:.3f} macro-F1={rep['macro_f1_6class']:.3f}")
        if best is None or rep["binary_f1"] > best[0]["binary_f1"]:
            best = (rep, pipe)

    TFIDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best[1], TFIDF_PATH, compress=3)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "baseline_tuning.json").write_text(json.dumps(log, indent=2))
    print(f"kept alpha={best[0]['alpha']} -> {TFIDF_PATH}")


if __name__ == "__main__":
    main()
