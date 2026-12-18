"""Fetch the LLM-labelled corpus, then make a fixed train/val/test split.

`fetch` needs network access to the Hugging Face Hub (it runs in GitHub
Actions if your machine can't reach it). Everything after that is offline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, DATASET_ID, MAX_CHARS, NUM_CLASSES, SEED

SPLITS = ("train", "val", "test")


def score_to_label(score: float) -> int:
    """Teacher scores are 0..5; round and clip anything odd."""
    return int(np.clip(round(float(score)), 0, NUM_CLASSES - 1))


def fetch(n_rows: int, out_path: Path, max_chars: int = MAX_CHARS, seed: int = SEED) -> pd.DataFrame:
    """Stream a shuffled sample of the annotations and save it as parquet."""
    from datasets import load_dataset  # only needed here

    ds = load_dataset(DATASET_ID, split="train", streaming=True)
    print("columns:", ds.column_names if ds.column_names else "unknown")
    ds = ds.shuffle(seed=seed, buffer_size=20_000)
    rows = []
    for ex in ds:
        text = ex["text"] or ""
        row = {
            "text": text[:max_chars],
            "label": score_to_label(ex["score"]),
            "n_chars": len(text),
        }
        if "prompt" in ex and ex["prompt"]:
            row["prompt_chars"] = len(ex["prompt"])
        rows.append(row)
        if len(rows) >= n_rows:
            break
    df = pd.DataFrame(rows).drop_duplicates(subset="text").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"saved {len(df)} rows to {out_path}")
    print(df["label"].value_counts().sort_index().to_string())
    return df


def split(
    df: pd.DataFrame, val_frac: float = 0.08, test_frac: float = 0.2, seed: int = SEED
) -> dict[str, pd.DataFrame]:
    """Stratified, deterministic split. Same input and seed -> same split."""
    from sklearn.model_selection import train_test_split

    if not 0 < val_frac < 1 or not 0 < test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("fractions must be in (0, 1) and sum to < 1")
    rest, test = train_test_split(df, test_size=test_frac, stratify=df["label"], random_state=seed)
    rel_val = val_frac / (1 - test_frac)
    train, val = train_test_split(rest, test_size=rel_val, stratify=rest["label"], random_state=seed)
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def load_split(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    if name not in SPLITS and not name.endswith(".parquet"):
        raise ValueError(f"unknown split {name!r}")
    path = Path(name) if name.endswith(".parquet") else data_dir / f"{name}.parquet"
    return pd.read_parquet(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--n", type=int, default=50_000)
    f.add_argument("--out", type=Path, default=DATA_DIR / "raw.parquet")
    s = sub.add_parser("split")
    s.add_argument("--raw", type=Path, default=DATA_DIR / "raw.parquet")
    s.add_argument("--ci-sample", type=int, default=1000, help="rows of test to keep for CI")
    args = ap.parse_args()

    if args.cmd == "fetch":
        fetch(args.n, args.out)
    else:
        parts = split(pd.read_parquet(args.raw))
        stats = {}
        for name, part in parts.items():
            part.to_parquet(DATA_DIR / f"{name}.parquet", index=False)
            stats[name] = {
                "rows": len(part),
                "label_counts": {int(k): int(v) for k, v in part["label"].value_counts().sort_index().items()},
            }
        sample = parts["test"].head(args.ci_sample)
        sample.to_parquet(DATA_DIR / "ci_test_sample.parquet", index=False)
        stats["ci_test_sample"] = {"rows": len(sample)}
        (DATA_DIR / "split_stats.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
