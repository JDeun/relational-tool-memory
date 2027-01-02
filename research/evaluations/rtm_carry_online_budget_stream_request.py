"""R5354–5357. Reconstruct evidence at the request, before the second reply."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_stream_gate as gate
import torch

REG = "2fd0668555cc81f42b87b87476e519789d2b3e20"
evidence = gate.direct.evidence
factor = evidence.factor
pred = evidence.held.value.pred
ROOT = evidence.ROOT
METHODS = ("hedge", "reset", "long", "short")
SCORES = (
    "d1554831040307c68d106efadc91a9cc7bbbd89aa987f6aee73efa4ee26fd51e",
    "0b06ad2de01104bcc0b4c0f369cec0cdb4bf715565428c381b30b72052ef44f7",
    "584c407df6f443316c318e3268bc1dbf4560c46fe750ec274dd8f38fb04d56c6",
    "0a4012d82911691fe7a371e2324d9672ca60736f102fac9590f70b2c801ebd91",
)
LOGS = (
    "6bb9a60d08766471ce5f5f0cc2b175acf5464cd81f51944a851992ce3d3f46e8",
    "11b3ab83ff72f7ae5da484a922b12343cff7e8905442e3771b5b70d9148364ae",
    "8b39de5ba627489dce598b32397910629266c76adc748f1d9889e4c15fe5df99",
    "1aa4c8a8f9f1d32b3a3c33ebb4fc3eef4a0921da0f2791e2fefdc47e5cec3d5a",
)


def path(i, folder=ROOT):
    if i not in range(4):
        raise ValueError("Invalid repeat")
    return folder / f"rtm-autoresearch-{5354 + i}-stream-request.npz"


def marginal(log, received, which, reply):
    if not (
        log.shape == (2, 64)
        and np.isfinite(log).all()
        and received.shape == which.shape == reply.shape
        and received.ndim == 1
        and ((which >= 0) & (which < 4)).all()
        and ((reply == 0) | (reply == 1)).all()
    ):
        raise ValueError("Invalid six-observation prefix")
    err = (received[:, None] & 63) ^ np.arange(64)
    weights = factor.panel.WEIGHTS.reshape(-1, 64).sum(0)[err]
    weights *= ((err >> which[:, None]) & 1) == reply[:, None]
    wrong = weights * (err >> 5)
    peak = log.max(1, keepdims=True)
    mass = np.exp(log - peak)
    # Reduce each prefix over exactly 64 states in the same order, including tail rows.
    z = (mass[:, None] * weights).sum(-1)
    if (z <= 0).any():
        raise ValueError("Impossible first reply")
    chance = ((mass[:, None] * wrong).sum(-1)) / z
    common = np.exp(log - log.max())
    return np.stack(
        (
            chance,
            np.log(z) + peak,
            (common[:, None] * wrong).sum(-1),
            (common[:, None] * weights).sum(-1),
        )
    )


def row(args, slots, bits, steps, flips, first):
    np.testing.assert_array_equal(steps, args[3])
    counts = 1 << np.searchsorted(steps, np.arange(64), side="right")
    assert counts[steps[5]] == 64
    start = counts[: steps[5]].sum()
    loc = slice(start, start + 64)
    long = factor.tree(args, slots)[0, loc]
    with patch.object(evidence.base.age, "baseline", evidence.base.fast):
        short = factor.tree(args, slots)[0, loc]
    log = np.stack((long, short))
    which = first.ravel()
    received = np.tile(int(bits @ (1 << np.arange(8))) ^ flips, 2)
    reply = (np.tile(flips, 2) >> which) & 1
    packed = marginal(log, received, which, reply)
    for future in (64, 128, 192):
        np.testing.assert_array_equal(
            marginal(log, received ^ future, which, reply), packed
        )
    keys = np.stack([received & 63, which, reply], 1)
    _, first_ix, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    np.testing.assert_array_equal(packed, packed[..., first_ix[inv.reshape(-1)]])
    return packed.reshape(4, 2, 2, 9), len(which) - len(first_ix)


def choices(values, log, prior):
    p = np.stack([prior, np.full_like(prior, 0.5)])
    q = gate.pairs.posterior(p, log[1] - log[0])
    return np.concatenate([(1 - q) * values[0] + q * values[1], values])


def decide(i, t, original, data):
    h, b, old, p = gate.routing_inputs(i, t, {"error": original})
    values, log, num, den = data[:, :, t][:, :, h, b]
    score = choices(values, log, p[0])
    direct = []
    for r in (p[0], np.full_like(p[0], 0.5)):
        direct.append(((1 - r) * num[0] + r * num[1]) / ((1 - r) * den[0] + r * den[1]))
    err = float(abs(score[:2] - direct).max())
    assert err < 1e-10 and np.isfinite(score).all()
    w = gate.pairs.allocation(score)
    np.testing.assert_array_equal(w[..., ::2] + w[..., 1::2], 1)
    np.testing.assert_array_equal(w[2], old)
    np.testing.assert_array_equal(w[0, ..., :2], w[1, ..., :2])
    change = abs(w[:1, ..., ::2] - w[1:, ..., ::2]).mean((-2, -1))
    # Keep joint mass of allocation and subsequent use of the learned forecast.
    weights = np.stack([gate.compress(h, b, a, p) for a in w])
    np.testing.assert_array_equal(weights[:, 0].reshape(4, 8, -1).sum(-1), 16.0)
    return weights, change, err


def compute(i):
    assert (
        pred.sha(pred.output(i)) == SCORES[i]
        and pred.sha(evidence.path(5336 + i)) == LOGS[i]
    )
    with np.load(pred.inputs.path(i)) as d, np.load(pred.output(i)) as z:
        assert str(z["input"]) == pred.sha(pred.inputs.path(i))
        steps, flips = d["steps"], d["flips"]
        first, stop, original = z["first"], z["stop"], z["grid"][..., 5, 0]
    assert (
        steps[np.arange(256)[None, :, None], stop] + 2 <= steps[None, :, 5, None]
    ).all()
    src = pred.inputs.panels.panel(i)
    rows = []
    equal = 0
    with patch.object(factor.panel.ref, "panel", src):
        for h, (args, slots, bits) in enumerate(factor.panel.ref.rows()):
            packed, n = row(args, slots, bits, steps[h], flips[h], first[:, h])
            rows.append(packed)
            equal += n
            if h == 0 or (h + 1) % 64 == 0:
                print(5354 + i, h + 1, flush=True)
    data = np.stack(rows, axis=3)
    assert data.shape == (4, 2, 2, 256, 9) and equal > 0
    diff = float(abs(data[0, 0] - original).max())
    assert diff < 1e-10, diff
    weights, changes, errors = zip(
        *(decide(i, t, original, data) for t in range(2)), strict=True
    )
    return {
        "run": 5354 + i,
        "registration": REG,
        "scores": SCORES[i],
        "logs": LOGS[i],
        "methods": METHODS,
        "probability": data[0],
        "logEvidence": data[1],
        "duplicates": equal,
        "errors": [diff, *errors],
        "weights": np.stack(weights),
        "changes": np.stack(changes),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("runs", type=int, nargs="+", choices=range(5354, 5358))
    parser.add_argument("--folder", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for run in args.runs:
        dest = path(run - 5354, args.folder)
        if dest.exists():
            raise FileExistsError(dest)
        record = compute(run - 5354)
        with dest.open("xb") as f:
            np.savez_compressed(f, **record)
        print(run, record["errors"], pred.sha(dest), flush=True)
