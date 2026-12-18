"""Export the fine-tuned student to ONNX and quantise its weights to int8."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import ONNX_DIR, ONNX_FP32, ONNX_INT8, RESULTS_DIR, TORCH_DIR


class LogitsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        ).logits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TORCH_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(TORCH_DIR).eval()
    tok.save_pretrained(ONNX_DIR)  # writes tokenizer.json for the light runtime

    sample = tok(["a short example", "another, slightly longer example sentence"], padding=True, return_tensors="pt")
    torch.onnx.export(
        LogitsOnly(model),
        (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"]),
        str(ONNX_FP32),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["logits"],
        dynamic_axes={k: {0: "batch", 1: "seq"} for k in ("input_ids", "attention_mask", "token_type_ids")}
        | {"logits": {0: "batch"}},
        opset_version=args.opset,
        dynamo=False,
    )

    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(ONNX_FP32), str(ONNX_INT8), weight_type=QuantType.QInt8, per_channel=True)

    # Sanity check: ONNX fp32 must match PyTorch, int8 should be close.
    from .predict import OnnxPredictor, TorchPredictor

    texts = ["The mitochondria is the powerhouse of the cell. " * 20, "Buy cheap shoes now!!! Free shipping."]
    ref = TorchPredictor(TORCH_DIR).predict(texts)
    fp32 = OnnxPredictor(ONNX_FP32).predict(texts)
    int8 = OnnxPredictor(ONNX_INT8).predict(texts)
    check = {
        "max_abs_diff_fp32_vs_torch": float(np.max(np.abs(ref - fp32))),
        "max_abs_diff_int8_vs_torch": float(np.max(np.abs(ref - int8))),
        "size_mb_fp32": ONNX_FP32.stat().st_size / 1e6,
        "size_mb_int8": ONNX_INT8.stat().st_size / 1e6,
    }
    print(json.dumps(check, indent=2))
    if check["max_abs_diff_fp32_vs_torch"] > 1e-3:
        raise SystemExit("ONNX fp32 export does not match PyTorch")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "export_check.json").write_text(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()
