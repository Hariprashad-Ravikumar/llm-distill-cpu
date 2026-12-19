"""Score every available student on the held-out test split."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .config import ONNX_FP32, ONNX_INT8, RESULTS_DIR, TFIDF_PATH, TORCH_DIR
from .data import load_split
from .metrics import class_agreement, score_report
from .predict import make_predictor

AVAILABLE = {
    "tfidf_ridge": TFIDF_PATH,
    "minilm_torch_fp32": TORCH_DIR,
    "minilm_onnx_fp32": ONNX_FP32,
    "minilm_onnx_int8": ONNX_INT8,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backends", nargs="+", default=list(AVAILABLE), help="re-score only these; others are kept")
    args = ap.parse_args()

    df = load_split(args.split)
    if args.limit:
        df = df.head(args.limit)
    texts, labels = df["text"].tolist(), df["label"].to_numpy()

    out_path = RESULTS_DIR / "metrics.json"
    results = json.loads(out_path.read_text()) if out_path.exists() and args.backends != list(AVAILABLE) else {}
    preds = {}
    for name, path in AVAILABLE.items():
        if name not in args.backends:
            cached = RESULTS_DIR / f"preds_{name}.npy"
            if cached.exists():
                preds[name] = np.load(cached)
            continue
        if not path.exists():
            print(f"skip {name}: {path} missing")
            continue
        preds[name] = make_predictor(name).predict(texts)
        results[name] = score_report(labels, preds[name])
        np.save(RESULTS_DIR / f"preds_{name}.npy", preds[name])
        print(f"{name:20s} binary F1 {results[name]['binary_f1']:.3f}  macro-F1 {results[name]['macro_f1_6class']:.3f}")

    if "minilm_onnx_int8" in preds and "minilm_torch_fp32" in preds:
        results["int8_vs_fp32_class_agreement"] = class_agreement(
            preds["minilm_onnx_int8"], preds["minilm_torch_fp32"]
        )
    results["split"] = args.split
    results["teacher_label_counts"] = {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
    out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
