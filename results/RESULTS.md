## Accuracy against the LLM's labels (held-out test split)

10,000 documents the students never saw. "Keep" means score >= 3, the FineWeb-Edu filter.

| Student | Keep/drop F1 | Precision | Recall | 6-class accuracy | 6-class macro-F1 | Within ±1 | Spearman |
|---|---|---|---|---|---|---|---|
| TF-IDF + ridge | 0.478 | 0.638 | 0.382 | 0.578 | 0.419 | 0.973 | 0.619 |
| MiniLM-L6, PyTorch fp32 | 0.642 | 0.660 | 0.624 | 0.687 | 0.556 | 0.989 | 0.744 |
| MiniLM-L6, ONNX fp32 | 0.642 | 0.660 | 0.624 | 0.687 | 0.556 | 0.989 | 0.744 |
| MiniLM-L6, ONNX int8 | 0.645 | 0.667 | 0.624 | 0.688 | 0.558 | 0.989 | 0.744 |

int8 and fp32 put 98.2% of test documents in the same class.

## Speed and memory on CPU

Measured on Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs, 16.9 GB RAM), 4 threads, Python 3.13.18. Latency is one document per request, tokenisation included. Throughput uses batches.

| Student | On disk | p50 latency | p95 latency | Throughput | Peak RSS |
|---|---|---|---|---|---|
| TF-IDF + ridge | 3.2 MB | 0.97 ms | 1.48 ms | 2,040 docs/s | 250 MB |
| MiniLM-L6, PyTorch fp32 | 90.9 MB | 21.56 ms | 23.99 ms | 62 docs/s | 1,098 MB |
| MiniLM-L6, ONNX fp32 | 90.9 MB | 15.70 ms | 17.02 ms | 62 docs/s | 543 MB |
| MiniLM-L6, ONNX int8 | 23.0 MB | 9.95 ms | 10.97 ms | 105 docs/s | 471 MB |

## Cost per 1,000 documents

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
