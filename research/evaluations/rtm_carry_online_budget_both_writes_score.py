"""R3990-4004. Hold crossed histories and Brier comparisons fixed across input changes."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_both_writes as training
import rtm_carry_online_budget_centered_correction_score as old
import torch

PATH = old.PATH.with_name("rtm-autoresearch-3944-centered-score.json")
LOCK = "960aae8605df23942f9f5d5aeeacec102c0732c55d35e8f7aa611b511719f6c3"


def check_inputs(data, features, check):
    assert set(data) == set(features) | {"requestMean", "requestScale"}
    mu, scale = data["requestMean"], data["requestScale"]
    assert mu.shape == scale.shape == (8,) and min(scale) >= 0.05
    x = data["x"].reshape(-1, 2, 8)
    raw = features["x"].reshape(-1, 2, 8)
    np.testing.assert_array_equal(x[:, 1], raw[:, 1])
    np.testing.assert_allclose(x[:, 0] * scale + mu, raw[:, 0], atol=1e-14, rtol=0)
    assert not x[:, 0, 0].any() and not x[:, 1, 0].any()
    if not check:
        for seed in training.dual.train.SEEDS:
            with np.load(training.output(seed)) as z:
                assert z["neutral"].shape == (6,) and z["neutral"].max() < 1e-9


def report(check):
    assert old.swap.sha(PATH) == LOCK
    saved = json.loads(PATH.read_text())
    with patch.object(old.base, "training", old.training):
        _, _, _, centered, hashes = old.base.load(False)
    assert hashes == saved["weights"]
    old.report(
        check,
        candidate=training,
        run=4004,
        registration="959d6b25",
        seeds=tuple(range(400401, 400407)),
        extra=(saved, centered, LOCK, check_inputs),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    report(p.parse_args().check)
