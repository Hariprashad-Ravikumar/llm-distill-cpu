"""Shared paths and defaults. Everything is overridable from the CLI."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("DISTILL_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
CONFIG_DIR = ROOT / "configs"

# Teacher labels: 0-5 educational-value scores written by Llama-3-70B-Instruct.
DATASET_ID = "HuggingFaceFW/fineweb-edu-llama3-annotations"
# Student starting point: a 6-layer, 384-wide MiniLM sentence encoder (22.7M params).
BASE_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

SEED = 42
NUM_CLASSES = 6  # scores 0..5
EDU_THRESHOLD = 3  # FineWeb-Edu keeps documents scoring >= 3
MAX_LEN = 256  # student context, in WordPiece tokens
MAX_CHARS = 4000  # stored text per document (the student only reads ~1k chars)

TFIDF_PATH = MODELS_DIR / "tfidf_ridge.joblib"
TORCH_DIR = MODELS_DIR / "minilm-edu"
ONNX_DIR = MODELS_DIR / "onnx"
ONNX_FP32 = ONNX_DIR / "model_fp32.onnx"
ONNX_INT8 = ONNX_DIR / "model_int8.onnx"
