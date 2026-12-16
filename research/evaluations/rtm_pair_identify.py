"""R870. Identify copied evidence using unlabeled four-notice patterns."""

from itertools import product

import numpy as np
import rtm_pair_duplicates as repeated
import torch

WORLDS = {"A": (0.5, 0.2), "B": (0.0, (1 - np.sqrt(0.68)) / 2)}
BITS = tuple(product((0, 1), repeat=3))


def moments(copy, error):
    groups = list(product((0, 1), repeat=4))
    p = np.array([repeated.law(bits, copy, error).mean() for bits in groups])
    np.testing.assert_allclose(p.sum(), 1, rtol=0, atol=1e-12)
    split = sum(v for bits, v in zip(groups, p, strict=True) if len(set(bits[:3])) == 2)
    tied = sum(v for bits, v in zip(groups, p, strict=True) if sum(bits) == 2)
    u = error * (1 - error)
    np.testing.assert_allclose([split, tied], [3 * (1 - copy) * u, 6 * (1 - copy) * u * u], rtol=0, atol=1e-12)
    return split, tied


def invert(split, tied):
    if split <= 0 or tied <= 0:
        raise ValueError("no discordant evidence")
    u = tied / (2 * split)
    if u > 0.25 + 1e-12:
        raise ValueError("incompatible pattern rates")
    return 1 - split / (3 * u), (1 - np.sqrt(max(0.0, 1 - 4 * u))) / 2


def identify():
    curves = {}
    for k, (c, e) in WORLDS.items():
        probs = np.array([repeated.law(bits, c, e) for bits in BITS])
        split, tied = moments(c, e)
        recovered = invert(split, tied)
        np.testing.assert_allclose(recovered, [c, e], rtol=0, atol=1e-12)
        curves[k] = {
            "split": float(split),
            "tied": float(tied),
            "recovered": list(map(float, recovered)),
            "marginal": probs.mean(-1).tolist(),
            "posterior": (probs[:, 1] / probs.sum(-1)).tolist(),
        }
    gap = {
        k: max(abs(a - b) for a, b in zip(curves["A"][k], curves["B"][k], strict=True))
        for k in ("marginal", "posterior")
    }
    return {"worlds": curves, "gap": gap, "pass": gap["marginal"] < 1e-12 and gap["posterior"] >= 0.05}


def compare(pairs, y, novel):
    _, off, on, r = np.moveaxis(pairs, 2, 0)
    target = y[:, None, :, None, None, :]
    risk = {k: {} for k in WORLDS}
    for bits in BITS:
        prob = {k: repeated.law(bits, *v) for k, v in WORLDS.items()}
        estimates = prob | {"mix": 0.5 * (prob["A"] + prob["B"])}
        for choice, obs in estimates.items():
            pred = off + repeated.posterior(r, obs) * (on - off)
            loss = (pred - target) ** 2
            for k, weight in prob.items():
                inc = (weight.reshape(1, 2, 1, 1, 1, 1) * loss).mean((1, 3, 4, 5))
                risk[k][choice] = risk[k].get(choice, 0) + inc
    avg = {k: (risk["A"][k] + risk["B"][k]) / 2 for k in estimates}
    summaries = {world: {k: float(v.mean()) for k, v in row.items()} for world, row in (risk | {"avg": avg}).items()}
    gain = {}
    for k in WORLDS:
        diff = avg[k] - avg["mix"]
        gain[k] = {
            "mean": float(diff.mean()),
            "novel": float(diff[novel].mean()),
            "bounds": repeated.pair.audit.bootstrap(diff.reshape(4, 4, 8).mean(-1)),
        }
    return {"brier": summaries, "gain": gain, "mixBetter": min(g["mean"] for g in gain.values()) > 0}


if __name__ == "__main__":
    torch.set_num_threads(1)
    reports = {k: compare(*args) for k, args in zip(("827", "848"), repeated.panels(), strict=True)}
    repeated.signed.b.decoder.print_report(
        {
            "run": 870,
            "newTargets": 0,
            "heldTargets": 2048,
            "simulated": True,
            "identification": identify(),
            "panels": reports,
        }
    )
