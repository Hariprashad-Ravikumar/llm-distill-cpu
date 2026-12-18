"""One interface over every student: `predict(texts) -> np.ndarray of scores`.

The ONNX path needs only numpy, tokenizers and onnxruntime, which is the whole
deployment footprint. The PyTorch path exists for the fp32 reference numbers.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .config import MAX_LEN, ONNX_DIR, ONNX_FP32, ONNX_INT8, TFIDF_PATH, TORCH_DIR


def default_threads() -> int:
    return int(os.environ.get("DISTILL_THREADS", os.cpu_count() or 1))


class TfidfPredictor:
    name = "tfidf_ridge"

    def __init__(self, path: Path = TFIDF_PATH):
        import joblib

        self.pipe = joblib.load(path)

    def predict(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        return np.asarray(self.pipe.predict(list(texts)), dtype=np.float32)


class TorchPredictor:
    name = "minilm_torch_fp32"

    def __init__(self, model_dir: Path = TORCH_DIR, max_len: int = MAX_LEN, threads: int | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(threads or default_threads())
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.max_len = max_len

    def predict(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                enc = self.tok(
                    list(texts[i : i + batch_size]),
                    truncation=True,
                    max_length=self.max_len,
                    padding=True,
                    return_tensors="pt",
                )
                out.append(self.model(**enc).logits.squeeze(-1).float().numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


class OnnxPredictor:
    def __init__(
        self,
        onnx_path: Path = ONNX_INT8,
        tokenizer_dir: Path = ONNX_DIR,
        max_len: int = MAX_LEN,
        threads: int | None = None,
    ):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.name = "minilm_onnx_int8" if "int8" in Path(onnx_path).name else "minilm_onnx_fp32"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or default_threads()
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.sess.get_inputs()}
        self.tok = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
        self.tok.enable_truncation(max_length=max_len)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")

    def _feeds(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        encs = self.tok.encode_batch(list(texts))
        feeds = {
            "input_ids": np.array([e.ids for e in encs], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64),
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
        return feeds

    def predict(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            (logits,) = self.sess.run(["logits"], self._feeds(texts[i : i + batch_size]))
            out.append(logits.reshape(-1).astype(np.float32))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


BACKENDS = ("tfidf_ridge", "minilm_torch_fp32", "minilm_onnx_fp32", "minilm_onnx_int8")


def make_predictor(name: str, threads: int | None = None):
    if name == "tfidf_ridge":
        return TfidfPredictor()
    if name == "minilm_torch_fp32":
        return TorchPredictor(threads=threads)
    if name == "minilm_onnx_fp32":
        return OnnxPredictor(ONNX_FP32, threads=threads)
    if name == "minilm_onnx_int8":
        return OnnxPredictor(ONNX_INT8, threads=threads)
    raise ValueError(f"unknown backend {name!r}; choose from {BACKENDS}")
