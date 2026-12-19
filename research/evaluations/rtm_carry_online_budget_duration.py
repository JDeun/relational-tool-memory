"""R4964–4967. Causal direction of verification under two duration priors."""

import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_short_value as old
import torch

REG = "686df1580c28c570dbb87aa1e9bea814d258c7ff"
factor = old.factor
age = factor.trial.factors.age
baseline = age.baseline


def fast(n):
    start, _ = baseline(n)
    return start, 0.25 * 0.75 ** np.arange(n)


def path(i, folder=old.ROOT):
    return folder / f"rtm-autoresearch-{4964 + i}-duration.npz"


def forecast(raw, s, bits, which, answer):
    posterior = factor.posterior(raw, s, bits, which, answer)
    u = int(s[5]) + 2
    for j in (6, 7):
        other = factor.posterior(raw, s, bits ^ (1 << j), which, answer)
        np.testing.assert_array_equal(
            other[..., : s[j], :, :], posterior[..., : s[j], :, :]
        )
    pred = posterior[..., 1].sum(-1)
    assert pred.min() >= 0 and pred.max() < 1 + 1e-12
    pred[..., :u] = 0
    return pred


def capture(i, folder):
    target = path(i, folder)
    assert not target.exists()
    d, f, _, _ = old.archive.load(i)
    source = old.pred.inputs.panels.panel(i)
    rows = []
    error = 0.0
    np.testing.assert_allclose(age.hazard(fast(64)[1]), 0.25, atol=1e-8, rtol=0)
    start = perf_counter()
    with patch.object(factor.panel.ref, "panel", source):
        for h, (args, slots, bits) in enumerate(factor.panel.ref.rows()):
            s = d["steps"][h]
            np.testing.assert_array_equal(s, args[3])
            flips = d["flips"][h]
            received = int(bits @ (1 << np.arange(8))) ^ flips
            which = f["first"][:, h]
            replies = np.stack(
                [(np.tile(flips, 2) >> idx) & 1 for idx in (which.ravel(), 5)]
            )
            ref = forecast(factor.tree(args, slots), s, received, which, replies)
            with patch.object(age, "baseline", fast):
                raw = factor.tree(args, slots)
            alt = forecast(raw, s, received, which, replies)
            u = int(s[5]) + 2
            expected = np.stack([f["one"][:, h], f["pairs"][:, h, :, 5, :]])
            error = max(error, float(abs(expected[..., u:] - ref[..., u:]).max()))
            assert error < 1e-10
            rows.append(np.stack([ref, alt]))
            if (h + 1) % 64 == 0:
                print(i, h + 1, perf_counter() - start, flush=True)
    predictions = np.stack(rows, axis=3)
    assert predictions.shape == (2, 2, 2, 256, 9, 64)
    before, after = predictions
    assert np.max(abs(before - after)) > 1e-6
    errors = []
    for x in predictions:
        for t in range(2):
            n, err = factor.panel.prefix.audit(
                np.moveaxis(x[:, t], 0, -1), d["steps"], d["flips"]
            )
            assert n > 0 and err < 1e-10
            errors.append(float(err))
    np.savez_compressed(
        target,
        registration=REG,
        run=4964 + i,
        inputs=old.pred.sha(old.pred.inputs.path(i)),
        reader=old.pred.sha(old.pred.output(i)),
        prefix=errors,
        error=error,
        values=predictions,
    )
    print(target.name, old.pred.sha(target), error, max(errors), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, required=True)
    args = p.parse_args()
    if not __debug__:
        p.error("Assertions required")
    torch.set_num_threads(1)
    for i in range(4):
        capture(i, args.folder)
