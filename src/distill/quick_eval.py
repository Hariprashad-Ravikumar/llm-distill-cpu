"""Fast CPU check used in CI: evaluate the committed int8 model on a fixed
held-out sample, time it, and fail if F1 drops below a floor."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .config import DATA_DIR, ONNX_INT8
from .data import load_split
from .metrics import latency_summary, score_report
from .predict import OnnxPredictor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", type=Path, default=DATA_DIR / "ci_test_sample.parquet")
    ap.add_argument("--model", type=Path, default=ONNX_INT8)
    ap.add_argument("--min-f1", type=float, default=0.0)
    ap.add_argument("--n-latency", type=int, default=100)
    args = ap.parse_args()

    df = load_split(str(args.sample))
    model = OnnxPredictor(args.model)
    scores = model.predict(df["text"].tolist())
    rep = score_report(df["label"].to_numpy(), scores)

    texts = df["text"].tolist()[: args.n_latency]
    for t in texts[:10]:
        model.predict([t])
    lat = []
    for t in texts:
        s = time.perf_counter()
        model.predict([t])
        lat.append((time.perf_counter() - s) * 1000)
    rep["latency"] = latency_summary(lat)
    rep["cpus"] = os.cpu_count()
    print(json.dumps(rep, indent=2))

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("### Quick CPU eval (int8 ONNX)\n\n| Metric | Value |\n|---|---|\n")
            for k in ("n", "binary_f1", "binary_precision", "binary_recall", "accuracy_6class", "macro_f1_6class"):
                f.write(f"| {k} | {rep[k]:.3f} |\n" if isinstance(rep[k], float) else f"| {k} | {rep[k]} |\n")
            f.write(f"| p50 latency | {rep['latency']['p50_ms']:.1f} ms |\n| p95 latency | {rep['latency']['p95_ms']:.1f} ms |\n")
            f.write(f"| CPUs | {rep['cpus']} |\n")
    if rep["binary_f1"] < args.min_f1:
        raise SystemExit(f"binary F1 {rep['binary_f1']:.3f} is below the floor {args.min_f1}")


if __name__ == "__main__":
    main()
