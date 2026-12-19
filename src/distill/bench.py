"""CPU latency, throughput and memory for each student.

Each backend runs in its own fresh Python process so memory numbers are not
polluted by the others. Latency is per single-document request (batch of 1,
tokenisation included). Throughput is documents/second with batching.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time

import psutil

from .config import ONNX_FP32, ONNX_INT8, RESULTS_DIR, TFIDF_PATH, TORCH_DIR


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3  # Linux reports KiB


def _disk_mb(name: str) -> float:
    if name == "tfidf_ridge":
        return TFIDF_PATH.stat().st_size / 1e6
    if name == "minilm_torch_fp32":
        return sum(p.stat().st_size for p in TORCH_DIR.glob("*.safetensors")) / 1e6
    return (ONNX_INT8 if name.endswith("int8") else ONNX_FP32).stat().st_size / 1e6


def worker(name: str, n_latency: int, n_throughput: int, threads: int, texts_path: str) -> dict:
    from .metrics import latency_summary
    from .predict import make_predictor

    with open(texts_path) as f:  # small JSON, so peak RSS reflects the model, not the dataset
        texts = json.load(f)
    rss_before = _rss_mb()
    t0 = time.perf_counter()
    model = make_predictor(name, threads=threads)
    load_s = time.perf_counter() - t0
    rss_loaded = _rss_mb()

    for t in texts[:20]:  # warm-up
        model.predict([t])
    lat = []
    for t in texts[:n_latency]:
        s = time.perf_counter()
        model.predict([t])
        lat.append((time.perf_counter() - s) * 1000)

    batch = 256 if name == "tfidf_ridge" else 32
    docs = texts[:n_throughput]
    s = time.perf_counter()
    model.predict(docs, batch_size=batch)
    tput = len(docs) / (time.perf_counter() - s)

    return {
        "backend": name,
        "threads": threads,
        "load_seconds": load_s,
        "disk_mb": _disk_mb(name),
        "rss_model_mb": rss_loaded - rss_before,
        "peak_rss_mb": _peak_rss_mb(),
        "latency_batch1": latency_summary(lat),
        "n_latency": len(lat),
        "throughput_docs_per_s": tput,
        "throughput_batch_size": batch,
        "n_throughput": len(docs),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--backends", nargs="+", default=["tfidf_ridge", "minilm_torch_fp32", "minilm_onnx_fp32", "minilm_onnx_int8"])
    ap.add_argument("--n-latency", type=int, default=500)
    ap.add_argument("--n-throughput", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--split", default="test", help="split name (worker: path to a JSON list of texts)")
    ap.add_argument("--out", default=str(RESULTS_DIR / "bench.json"))
    args = ap.parse_args()

    if args.worker:
        print(json.dumps(worker(args.worker, args.n_latency, args.n_throughput, args.threads, args.split)))
        return

    import tempfile

    from .data import load_split

    n_docs = max(args.n_latency + 20, args.n_throughput)
    texts = load_split(args.split)["text"].head(n_docs).tolist()
    tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(texts, tmp)
    tmp.close()

    results = []
    for name in args.backends:
        cmd = [sys.executable, "-m", "distill.bench", "--worker", name, "--n-latency", str(args.n_latency),
               "--n-throughput", str(args.n_throughput), "--threads", str(args.threads), "--split", tmp.name]
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads))
        out = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
        res = json.loads(out.stdout.strip().splitlines()[-1])
        results.append(res)
        lat = res["latency_batch1"]
        print(f"{name:20s} p50 {lat['p50_ms']:7.2f} ms  p95 {lat['p95_ms']:7.2f} ms  "
              f"{res['throughput_docs_per_s']:8.1f} docs/s  peak RSS {res['peak_rss_mb']:7.0f} MB")

    os.unlink(tmp.name)
    machine = {
        "cpu": platform.processor() or platform.machine(),
        "cpu_model": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    with open(args.out, "w") as f:
        json.dump({"machine": machine, "results": results}, f, indent=2)


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


if __name__ == "__main__":
    main()
