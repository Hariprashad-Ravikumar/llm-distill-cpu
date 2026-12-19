"""Fine-tune a small encoder to regress the teacher's 0-5 score, on CPU.

A single regression output (MSE loss) respects the ordering of the scores; we
round and clip at inference time, as the FineWeb-Edu classifier does.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .config import MAX_LEN, MODELS_DIR, RESULTS_DIR, SEED, TORCH_DIR
from .data import load_split
from .metrics import score_report


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode(tok, texts, max_len):
    enc = tok(list(texts), truncation=True, max_length=max_len)
    return [torch.tensor(ids) for ids in enc["input_ids"]]


def batches(ids, labels, batch_size, shuffle, rng, pad_to=0):
    order = list(range(len(ids)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        x = pad_sequence([ids[j] for j in idx], batch_first=True, padding_value=0)
        if pad_to and x.shape[1] < pad_to:  # fixed shapes keep oneDNN's kernel cache warm
            x = torch.nn.functional.pad(x, (0, pad_to - x.shape[1]))
        mask = (x != 0).long()
        y = torch.tensor([labels[j] for j in idx], dtype=torch.float32) if labels is not None else None
        yield x, mask, y


@torch.inference_mode()
def predict(model, ids, batch_size=64):
    model.eval()
    out = []
    for x, mask, _ in batches(ids, None, batch_size, False, None):
        out.append(model(input_ids=x, attention_mask=mask).logits.squeeze(-1))
    model.train()
    return torch.cat(out).numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=MODELS_DIR / "base")
    ap.add_argument("--out", type=Path, default=TORCH_DIR)
    ap.add_argument("--max-train", type=int, default=0, help="0 = use the whole train split")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--attn-dropout",
        type=float,
        default=0.0,
        help="attention dropout; 0 makes CPU training ~3x faster (masked SDPA falls back to a slow path with dropout)",
    )
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast (fast on CPUs with AMX/AVX512-BF16)")
    args = ap.parse_args()

    set_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)

    train, val = load_split("train"), load_split("val")
    if args.max_train and args.max_train < len(train):
        train = train.sample(n=args.max_train, random_state=args.seed).reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=1, problem_type="regression", attention_probs_dropout_prob=args.attn_dropout
    )
    t0 = time.perf_counter()
    train_ids = encode(tok, train["text"], args.max_len)
    val_ids = encode(tok, val["text"], args.max_len)
    labels = train["label"].astype(float).tolist()
    print(f"tokenised {len(train_ids)} train / {len(val_ids)} val in {time.perf_counter() - t0:.0f}s")

    steps_per_epoch = math.ceil(len(train_ids) / args.batch_size)
    total = int(steps_per_epoch * args.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    loss_fn = torch.nn.MSELoss()

    log, best_f1, step = [], -1.0, 0
    t_start = time.perf_counter()
    model.train()
    while step < total:
        for x, mask, y in batches(train_ids, labels, args.batch_size, True, rng, pad_to=args.max_len):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
                logits = model(input_ids=x, attention_mask=mask).logits.squeeze(-1)
            loss = loss_fn(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 25 == 0:
                rate = step / (time.perf_counter() - t_start)
                print(f"step {step}/{total} loss {loss.item():.3f} ({rate:.2f} steps/s)", flush=True)
            if step % args.eval_every == 0 or step == total:
                rep = score_report(val["label"], predict(model, val_ids))
                rep.update(step=step, elapsed_s=time.perf_counter() - t_start)
                log.append(rep)
                print(f"  val binary F1 {rep['binary_f1']:.3f} macro-F1 {rep['macro_f1_6class']:.3f}", flush=True)
                if rep["binary_f1"] > best_f1:
                    best_f1 = rep["binary_f1"]
                    model.save_pretrained(args.out)
                    tok.save_pretrained(args.out)
            if step >= total:
                break

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "base_model": str(args.base),
        "train_rows": len(train_ids),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_len": args.max_len,
        "threads": torch.get_num_threads(),
        "bf16_autocast": args.bf16,
        "attn_dropout": args.attn_dropout,
        "train_seconds": time.perf_counter() - t_start,
        "best_val_binary_f1": best_f1,
        "log": log,
    }
    (RESULTS_DIR / "train_log.json").write_text(json.dumps(summary, indent=2))
    print(f"best val binary F1 {best_f1:.3f}; saved to {args.out}")


if __name__ == "__main__":
    main()
