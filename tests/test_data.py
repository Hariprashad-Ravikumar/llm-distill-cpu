import pandas as pd
import pytest

from distill.data import score_to_label, split


def _toy(n=600):
    return pd.DataFrame({"text": [f"doc {i}" for i in range(n)], "label": [i % 6 for i in range(n)]})


def test_score_to_label():
    assert [score_to_label(s) for s in (-1, 0, 2.4, 2.6, 5, 9)] == [0, 0, 2, 3, 5, 5]


def test_split_is_deterministic_disjoint_and_stratified():
    a, b = split(_toy()), split(_toy())
    for name in ("train", "val", "test"):
        pd.testing.assert_frame_equal(a[name], b[name])
    texts = [set(a[n]["text"]) for n in ("train", "val", "test")]
    assert not (texts[0] & texts[1]) and not (texts[0] & texts[2]) and not (texts[1] & texts[2])
    assert sum(len(t) for t in texts) == 600
    counts = a["test"]["label"].value_counts()
    assert counts.max() - counts.min() <= 1


def test_split_rejects_bad_fractions():
    with pytest.raises(ValueError):
        split(_toy(), val_frac=0.5, test_frac=0.5)
