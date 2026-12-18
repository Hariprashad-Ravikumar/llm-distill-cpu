import json

import pytest

from distill.cost import LLMPrice, cpu_cost_per_1k, estimate_tokens, llm_cost_per_1k, load_prices


def test_llm_cost_per_1k():
    price = LLMPrice("p", "m", input_usd_per_m=1.0, output_usd_per_m=2.0, source="s", retrieved="d")
    # 1,000 requests x (1,000 in * $1/M + 100 out * $2/M) = $1.20
    assert llm_cost_per_1k(1000, 100, price) == pytest.approx(1.2)


def test_cpu_cost_per_1k():
    # 100 docs/s -> 1,000 docs take 10 s; at $0.36/h that's $0.001
    assert cpu_cost_per_1k(100, 0.36) == pytest.approx(0.001)
    with pytest.raises(ValueError):
        cpu_cost_per_1k(0, 1.0)


def test_estimate_tokens():
    assert estimate_tokens(4000) == 1000
    with pytest.raises(ValueError):
        estimate_tokens(-1)


def test_prices_file_is_complete():
    llms, cpu = load_prices()
    assert llms, "need at least one LLM price"
    for p in llms:
        assert p.input_usd_per_m > 0 and p.output_usd_per_m > 0
        assert p.source.startswith("https://") and p.retrieved
    assert cpu.usd_per_hour > 0 and cpu.vcpus > 0 and cpu.source.startswith("https://")


def test_load_prices_custom_path(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({
        "llm": [{"provider": "a", "model": "b", "input_usd_per_m": 1, "output_usd_per_m": 1,
                 "source": "https://x", "retrieved": "2026-01-01"}],
        "cpu": {"instance": "c", "vcpus": 2, "usd_per_hour": 0.1, "source": "https://y", "retrieved": "2026-01-01"},
    }))
    llms, cpu = load_prices(path)
    assert llms[0].model == "b" and cpu.vcpus == 2
