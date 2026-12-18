"""Cost model: hosted-LLM labelling versus a CPU-served student.

All prices live in configs/prices.json with their source and the date they were
read, so the numbers can be re-checked and updated without touching code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import CONFIG_DIR

CHARS_PER_TOKEN = 4.0  # common rule of thumb for English with Llama-3-style BPE


@dataclass(frozen=True)
class LLMPrice:
    provider: str
    model: str
    input_usd_per_m: float
    output_usd_per_m: float
    source: str
    retrieved: str


@dataclass(frozen=True)
class CPUPrice:
    instance: str
    vcpus: int
    usd_per_hour: float
    source: str
    retrieved: str


def estimate_tokens(n_chars: float, chars_per_token: float = CHARS_PER_TOKEN) -> float:
    if n_chars < 0 or chars_per_token <= 0:
        raise ValueError("n_chars must be >= 0 and chars_per_token > 0")
    return n_chars / chars_per_token


def llm_cost_per_1k(input_tokens: float, output_tokens: float, price: LLMPrice) -> float:
    """USD for 1,000 requests with the given average tokens per request."""
    per_request = (
        input_tokens * price.input_usd_per_m + output_tokens * price.output_usd_per_m
    ) / 1e6
    return per_request * 1000


def cpu_cost_per_1k(throughput_rps: float, usd_per_hour: float) -> float:
    """USD for 1,000 requests on a machine that sustains `throughput_rps`.

    Assumes the machine is kept busy (batch scoring). Idle time costs the same
    per hour, so an under-used server is proportionally more expensive.
    """
    if throughput_rps <= 0:
        raise ValueError("throughput must be positive")
    seconds = 1000 / throughput_rps
    return usd_per_hour * seconds / 3600


def load_prices(path: Path | None = None) -> tuple[list[LLMPrice], CPUPrice]:
    path = path or CONFIG_DIR / "prices.json"
    raw = json.loads(Path(path).read_text())
    llms = [LLMPrice(**p) for p in raw["llm"]]
    cpu = CPUPrice(**raw["cpu"])
    return llms, cpu
