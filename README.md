# llm-distill-cpu

Can a 22M-parameter model on a small CPU stand in for a 70B LLM on a
labelling job? This repo distils the labels a large LLM wrote into a small encoder,
shrinks it to int8 with ONNX Runtime, and measures what you gain and what you give up:
accuracy against the LLM, latency, throughput, memory and cost per 1,000 documents.

Everything here ran on a 4-vCPU cloud VM with no GPU and no paid API.

## Results in one paragraph

The int8 student agrees with Llama-3-70B's keep/drop decision at **F1 0.645** on 10,000
held-out pages (TF-IDF baseline: 0.478), answers a single request in **~10 ms** on 4 vCPUs,
scores **~105 pages/s** in batches, and is **23 MB** on disk. Quantising to int8 cost no
accuracy (98% of pages land in the same class as fp32) and made it 1.7x faster than ONNX
fp32. Running it on a small cloud CPU works out to roughly **$0.0005 per 1,000 pages**,
against **$0.15 to $0.80** for the same pages through hosted Llama 3.3 70B, about 300x
cheaper than the cheapest provider listed. The catch: it matches the LLM less well than
Hugging Face's own classifier (F1 ~0.82), which trained on 11x more labels with a larger
encoder and longer context.

<!-- RESULTS:START -->
### Accuracy against the LLM's labels (held-out test split)

10,000 documents the students never saw. "Keep" means score >= 3, the FineWeb-Edu filter.

| Student | Keep/drop F1 | Precision | Recall | 6-class accuracy | 6-class macro-F1 | Within ±1 | Spearman |
|---|---|---|---|---|---|---|---|
| TF-IDF + ridge | 0.478 | 0.638 | 0.382 | 0.578 | 0.419 | 0.973 | 0.619 |
| MiniLM-L6, PyTorch fp32 | 0.642 | 0.660 | 0.624 | 0.687 | 0.556 | 0.989 | 0.744 |
| MiniLM-L6, ONNX fp32 | 0.642 | 0.660 | 0.624 | 0.687 | 0.556 | 0.989 | 0.744 |
| MiniLM-L6, ONNX int8 | 0.645 | 0.667 | 0.624 | 0.688 | 0.558 | 0.989 | 0.744 |

int8 and fp32 put 98.2% of test documents in the same class.

### Speed and memory on CPU

Measured on Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs, 16.9 GB RAM), 4 threads, Python 3.13.18. Latency is one document per request, tokenisation included. Throughput uses batches.

| Student | On disk | p50 latency | p95 latency | Throughput | Peak RSS |
|---|---|---|---|---|---|
| TF-IDF + ridge | 3.2 MB | 0.97 ms | 1.48 ms | 2,040 docs/s | 250 MB |
| MiniLM-L6, PyTorch fp32 | 90.9 MB | 21.56 ms | 23.99 ms | 62 docs/s | 1,098 MB |
| MiniLM-L6, ONNX fp32 | 90.9 MB | 15.70 ms | 17.02 ms | 62 docs/s | 543 MB |
| MiniLM-L6, ONNX int8 | 23.0 MB | 9.95 ms | 10.97 ms | 105 docs/s | 471 MB |

### Cost per 1,000 documents

Teacher: about 965 input tokens (mean length of the stored teacher prompts, at 4 characters per token) and about 150 output tokens per document.

| Option | USD per 1k docs | Price source (read on) |
|---|---|---|
| Llama 3.3 70B Instruct via Groq | $0.688 | [Groq](https://openrouter.ai/meta-llama/llama-3.3-70b-instruct/pricing) (2026-12-18) |
| Llama 3.3 70B Instruct via Amazon Bedrock | $0.803 | [Amazon Bedrock](https://openrouter.ai/meta-llama/llama-3.3-70b-instruct/pricing) (2026-12-18) |
| Llama 3.3 70B Instruct via DeepInfra (Turbo, cheapest listed) | $0.145 | [DeepInfra (Turbo, cheapest listed)](https://openrouter.ai/meta-llama/llama-3.3-70b-instruct/pricing) (2026-12-18) |
| MiniLM-L6, ONNX int8 on AWS c7i.xlarge ($0.1785/h) | $0.00047 | [AWS c7i.xlarge](https://www.doit.com/compute/spot/us-east-1/c7i.xlarge) (2026-12-18) |
| MiniLM-L6, ONNX fp32 on AWS c7i.xlarge ($0.1785/h) | $0.00080 | [AWS c7i.xlarge](https://www.doit.com/compute/spot/us-east-1/c7i.xlarge) (2026-12-18) |
| TF-IDF + ridge on AWS c7i.xlarge ($0.1785/h) | $0.00002 | [AWS c7i.xlarge](https://www.doit.com/compute/spot/us-east-1/c7i.xlarge) (2026-12-18) |

CPU cost assumes this machine's measured throughput carries over to the 4-vCPU instance and that the instance stays busy. Treat it as an order of magnitude.
<!-- RESULTS:END -->

## The task and why this dataset

[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) was built by
asking **Llama-3-70B-Instruct** to score web pages for educational value (0 to 5) and then
training a small classifier to copy those scores across billions of pages. Hugging Face
released ~450k of the raw LLM annotations as
[`HuggingFaceFW/fineweb-edu-llama3-annotations`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-llama3-annotations)
(ODC-By 1.0). That makes it a clean distillation benchmark:

- **Real teacher labels.** Every label was produced by a 70B LLM with a published prompt,
  so "accuracy" here means agreement with the LLM, which is exactly what distillation buys.
- **A real production use.** Scoring pages at web scale is the textbook case where an LLM
  is too slow and expensive and a small model is the only practical option.
- **A known reference point.** Hugging Face's own classifier (a frozen 109M-parameter
  embedding model plus a linear head, trained on ~410k annotations) reports a keep/drop F1
  of about 0.82 on its own held-out split. Different split and far more data, so it's a
  ceiling to aim at, not a like-for-like comparison.
- **Permissive licence**, and the teacher prompt is stored with every row, so the LLM's
  token count per request is measured rather than guessed.

The downstream decision is binary: FineWeb-Edu keeps a page when its score is **3 or
more**. That's the headline metric. Only about 9% of pages qualify, so plain accuracy
would flatter any model that says "drop" to everything.

## What's in the pipeline

| Step | Command | What it does |
|---|---|---|
| Fetch | `make fetch` | Streams a shuffled 50,000-row sample of the annotations and the base checkpoint ([`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache-2.0). Needs Hugging Face access; the `Fetch data and base model` workflow does the same in GitHub Actions. |
| Split | `make split` | Stratified 36k / 4k / 10k train / validation / test split, fixed seed. Saves a 1,000-document CI sample from the test split. |
| Baseline | `make baseline` | TF-IDF (word 1-2 grams) + ridge regression, regularisation picked on validation. |
| Train | `make train` | Fine-tunes MiniLM-L6 (6 layers, 384 wide) with a single regression output on the 0-5 score, 256 tokens, 2 epochs, on CPU. |
| Export | `make export` | ONNX export, ONNX Runtime graph fusion, then dynamic int8 weight quantisation (per-channel). Checks ONNX fp32 matches PyTorch. |
| Evaluate | `make evaluate` | Scores every student on the 10,000-document test split. |
| Benchmark | `make bench` | Each student in a fresh process: load time, peak memory, single-request latency (p50/p95/p99), batched throughput. |
| Report | `make report` | Writes `results/RESULTS.md` with accuracy, speed and cost tables. |

`make all` runs split through report. `make test` runs the unit tests; `make quick-eval`
is what CI runs.

### Three CPU details worth knowing

- **Attention dropout cost 3x.** With padding masks, PyTorch's fused attention falls back to
  a slow path when attention dropout is on. Setting attention dropout to 0 (hidden-layer
  dropout stays at 0.1) took a training step from ~2.7 s to ~0.9 s at batch 32 × 256 tokens.
- **bfloat16 autocast** roughly halves step time on CPUs with AMX / AVX512-BF16 (`--bf16`).
  Weights stay fp32, so the exported model is unaffected.

- **Export with eager attention, then let ONNX Runtime fuse it.** Exporting the model with
  PyTorch's SDPA attention produces a graph ONNX Runtime's BERT optimiser can't fuse; the
  int8 model then ran at ~40 pages/s. Exporting with `attn_implementation="eager"` lets the
  optimiser fuse attention, embeddings, GELU and layer norms, which took int8 to ~105
  pages/s with identical scores.

The first two brought 2 epochs over 36,000 documents down to about 42 minutes on 4 vCPUs.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # pinned, Python 3.13
pip install -r requirements-fetch.txt    # only for `make fetch`
make fetch all
```

Serving the int8 model needs only `onnxruntime`, `tokenizers` and `numpy`:

```python
from distill.predict import OnnxPredictor
model = OnnxPredictor()                   # models/onnx/model_int8.onnx
model.predict(["Photosynthesis converts light energy into chemical energy..."])
# -> array([2.9], dtype=float32); keep the page if round(score) >= 3
```

## CI

`.github/workflows/ci.yml` runs on every push: unit tests for the metric and cost code,
then a quick CPU eval of the committed int8 model on 1,000 held-out documents. It writes
the scores and latency to the job summary and fails if keep/drop F1 falls below 0.60
(the committed model scores 0.63 on that sample).

## Limitations, honestly

- **Agreement with an LLM is not correctness.** The teacher's scores are noisy; a student
  can't be checked against ground truth here, only against the teacher.
- **No LLM latency numbers.** No API was called, so the comparison is accuracy and cost,
  plus the student's own speed. Hosted LLM latency depends on provider and load.
- **Cost is an estimate.** LLM prices are list prices on the date shown and change often.
  The CPU figure assumes this VM's throughput carries over to the named instance and that
  it is kept busy; an idle server costs the same per hour.
- **Score 5 never appears** in the 50k sample (it's under 0.1% of the corpus), so the
  student has effectively learned 0-4.
- **Truncation.** The teacher saw an extract of up to ~1,800 characters inside its prompt;
  the student reads the first 256 WordPiece tokens (~1,000-1,200 characters).
- **Smaller data than the reference classifier** (36k vs ~410k training examples), chosen
  so training fits in under an hour on CPU.
- **int8 scoring a hair above fp32 is noise**, not a gain: the two agree on 98% of pages.
- **Benchmarks are from one machine.** Absolute latency will differ elsewhere; the ratios
  between students are the useful part.

## Licences and attribution

- Code: MIT (see `LICENSE`).
- Data: `HuggingFaceFW/fineweb-edu-llama3-annotations`, ODC-By 1.0. The labels were
  generated with Meta Llama 3; this repo trains a small classifier on them, as Hugging Face
  did for FineWeb-Edu. Check the Llama 3 licence terms for your own use.
- `data/ci_test_sample.parquet` is a 1,000-row excerpt of that dataset (text truncated),
  redistributed under ODC-By for CI.
- Base model: `sentence-transformers/all-MiniLM-L6-v2`, Apache-2.0.
