"""Download the student's starting checkpoint into models/base."""

from huggingface_hub import snapshot_download

from distill.config import BASE_MODEL_ID, MODELS_DIR

path = snapshot_download(
    BASE_MODEL_ID,
    local_dir=MODELS_DIR / "base",
    allow_patterns=[
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "special_tokens_map.json",
    ],
)
print("downloaded", BASE_MODEL_ID, "to", path)
