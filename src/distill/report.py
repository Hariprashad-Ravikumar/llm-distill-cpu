"""Turn metrics.json + bench.json + prices.json into results/RESULTS.md."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .config import DATA_DIR, RESULTS_DIR
from .cost import cpu_cost_per_1k, estimate_tokens, llm_cost_per_1k, load_prices

# The teacher prompt asks for a short justification (<100 words) and a score.
OUTPUT_TOKENS = 150
# Length of the FineWeb-Edu additive-scoring prompt without the document, used
# when the data has no prompt column (the template file is about 2.3 kB).
PROMPT_TEMPLATE_CHARS = 2300

LABELS = {
    "tfidf_ridge": "TF-IDF + ridge",
    "minilm_torch_fp32": "MiniLM-L6, PyTorch fp32",
    "minilm_onnx_fp32": "MiniLM-L6, ONNX fp32",
    "minilm_onnx_int8": "MiniLM-L6, ONNX int8",
}


def teacher_tokens() -> tuple[float, float, str]:
    import pandas as pd

    test = pd.read_parquet(DATA_DIR / "test.parquet")
    doc_chars = float(test["n_chars"].mean())
    if "prompt_chars" in test and test["prompt_chars"].notna().any():
        total_chars = float(test["prompt_chars"].mean())
        how = "mean length of the stored teacher prompts"
    else:
        total_chars = doc_chars + PROMPT_TEMPLATE_CHARS
        how = "mean document length plus the prompt template"
    return estimate_tokens(total_chars), float(OUTPUT_TOKENS), how


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text())
    bench = json.loads((RESULTS_DIR / "bench.json").read_text())
    llms, cpu = load_prices()
    by_backend = {r["backend"]: r for r in bench["results"]}

    lines = ["## Accuracy against the LLM's labels (held-out test split)", ""]
    n = next(v["n"] for k, v in metrics.items() if k in LABELS)
    lines.append(f"{n:,} documents the students never saw. \"Keep\" means score >= 3, the FineWeb-Edu filter.")
    lines.append("")
    lines.append("| Student | Keep/drop F1 | Precision | Recall | 6-class accuracy | 6-class macro-F1 | Within ±1 | Spearman |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for k, label in LABELS.items():
        if k not in metrics:
            continue
        m = metrics[k]
        lines.append(
            f"| {label} | {m['binary_f1']:.3f} | {m['binary_precision']:.3f} | {m['binary_recall']:.3f} | "
            f"{m['accuracy_6class']:.3f} | {m['macro_f1_6class']:.3f} | {m['within_1_accuracy']:.3f} | {m['spearman']:.3f} |"
        )
    if "int8_vs_fp32_class_agreement" in metrics:
        lines += ["", f"int8 and fp32 put {metrics['int8_vs_fp32_class_agreement']:.1%} of test documents in the same class."]

    m = bench["machine"]
    lines += ["", "## Speed and memory on CPU", "",
              f"Measured on {m['cpu_model']} ({m['logical_cpus']} logical CPUs, {m['ram_gb']} GB RAM), "
              f"{by_backend[next(iter(by_backend))]['threads']} threads, Python {m['python']}. "
              "Latency is one document per request, tokenisation included. Throughput uses batches.", "",
              "| Student | On disk | p50 latency | p95 latency | Throughput | Peak RSS |",
              "|---|---|---|---|---|---|"]
    for k, label in LABELS.items():
        if k not in by_backend:
            continue
        r = by_backend[k]
        lat = r["latency_batch1"]
        lines.append(
            f"| {label} | {r['disk_mb']:.1f} MB | {lat['p50_ms']:.2f} ms | {lat['p95_ms']:.2f} ms | "
            f"{r['throughput_docs_per_s']:,.0f} docs/s | {r['peak_rss_mb']:,.0f} MB |"
        )

    in_tok, out_tok, how = teacher_tokens()
    lines += ["", "## Cost per 1,000 documents", "",
              f"Teacher: about {in_tok:,.0f} input tokens ({how}, at 4 characters per token) "
              f"and about {out_tok:.0f} output tokens per document.", "",
              "| Option | USD per 1k docs | Price source (read on) |", "|---|---|---|"]
    for p in llms:
        c = llm_cost_per_1k(in_tok, out_tok, p)
        lines.append(f"| {p.model} via {p.provider} | ${c:.3f} | [{p.provider}]({p.source}) ({p.retrieved}) |")
    for k in ("minilm_onnx_int8", "minilm_onnx_fp32", "tfidf_ridge"):
        if k in by_backend:
            c = cpu_cost_per_1k(by_backend[k]["throughput_docs_per_s"], cpu.usd_per_hour)
            lines.append(
                f"| {LABELS[k]} on {cpu.instance} (${cpu.usd_per_hour}/h) | ${c:.5f} | "
                f"[{cpu.instance}]({cpu.source}) ({cpu.retrieved}) |"
            )
    lines += ["", "CPU cost assumes this machine's measured throughput carries over to the "
              f"{cpu.vcpus}-vCPU instance and that the instance stays busy. Treat it as an order of magnitude."]

    out = "\n".join(lines) + "\n"
    (RESULTS_DIR / "RESULTS.md").write_text(out)
    _splice_into_readme(out)
    print(out)


def _splice_into_readme(block: str) -> None:
    """Replace the text between the RESULTS markers in README.md, if present."""
    from .config import ROOT

    readme = ROOT / "README.md"
    if not readme.exists():
        return
    text = readme.read_text()
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if start in text and end in text:
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        demoted = block.replace("\n## ", "\n### ").replace("## ", "### ", 1)
        readme.write_text(f"{head}{start}\n{demoted}{end}{tail}")


if __name__ == "__main__":
    main()
