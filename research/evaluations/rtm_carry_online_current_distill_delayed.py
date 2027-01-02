"""R2183–2184. Mimic a frozen RTM correction with simple lookup tables."""

import sys

import numpy as np
import rtm_carry_online_current_distill as distill
import torch

model = distill.model
train = distill.train
trial = distill.previous.trial
NAMES = ("constant", "ordinal", "risk", "joint")
PATH = distill.PATH.with_name("rtm-autoresearch-2184-tables.npz")


def tables(error, correction):
    weights = np.broadcast_to(train.WEIGHT[None, :, None], error.shape)
    bounds = np.asarray(
        [train.anchor.select.quantile(error, i / 8) for i in range(1, 8)]
    )
    bins = np.searchsorted(bounds, error, side="left")
    overall = np.average(correction, weights=weights)
    ordinal = np.average(correction, axis=(0, 1), weights=weights)
    joint = np.tile(ordinal[:, None], (1, 8))
    risk = np.full(8, overall)
    for k in range(8):
        w = weights * (bins == k)
        if w.sum():
            risk[k] = np.average(correction, weights=w)
        m = w.sum((0, 1))
        np.divide((w * correction).sum((0, 1)), m, out=joint[:, k], where=m > 0)
    return {
        "bounds": bounds,
        "constant": np.asarray(overall),
        "ordinal": ordinal,
        "risk": risk,
        "joint": joint,
    }


def apply(table, x):
    b = np.searchsorted(table["bounds"], x, side="left")
    return np.stack(
        [
            np.broadcast_to(table["constant"], x.shape),
            np.broadcast_to(table["ordinal"], x.shape),
            table["risk"][b],
            table["joint"][np.arange(8), b],
        ]
    )


def policies(lock):
    assert model.sha(distill.PATH) == lock
    with np.load(distill.PATH) as f:
        x, test, _, cut = train.anchor.load(str(f["source"]))
        assert str(f["weights"]) == distill.WEIGHTS and abs(f["checks"]).max() < 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        raw = f["scores"]
    assert raw.shape == (128, 9, 8) and np.isfinite(raw).all()
    table = tables(x.numpy()[..., 0, 5], 2 * np.tanh(raw))
    error = test.numpy()[..., 0, 5]
    logits = np.log((error + 1e-5) / (cut + 1e-5)) + apply(table, error)
    hit = logits >= 0
    choices = np.where(hit.any(-1), hit.argmax(-1), -1)
    original = trial.decisions()
    steps, flips = original["steps"], original["flips"]
    train.anchor.select.validate_policy(choices, logits, flips, NAMES)
    start = np.where(choices >= 0, steps[np.arange(len(steps))[:, None], choices], 64)
    return {
        **table,
        "choices": choices,
        "start": start,
        "steps": steps,
        "flips": flips,
        "names": np.array(NAMES),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = policies(sys.argv[1])
    result = trial.replay(data, sys.argv[1])
    model.save(PATH, {**data, **result, "forecast": result["forecast"][1]})
