"""R879. Hold signed assignments and targets fixed while resampling notice histories."""

import argparse
from pathlib import Path

import numpy as np
import rtm_pair_worlds as worlds
import torch

periods = worlds.periods
SEED = 87901
N = 2048
LIKELIHOOD = np.stack(
    [[periods.trial.repeated.law(bits, *params) for params in periods.WORLDS] for bits in periods.trial.task.BITS]
)


def generate(truth):
    rng = np.random.Generator(np.random.PCG64(SEED))
    shape = (N, *truth.shape)
    old = rng.integers(2, size=shape)
    new = old ^ (rng.random(shape) < 0.25)
    c, e = np.array(periods.WORLDS).T
    past = rng.binomial(64, e[old])
    current = rng.binomial(16, e[new])
    duplicate = rng.random(shape) < c[new]
    err = rng.random((*shape, 3)) < e[new, ..., None]
    bits = np.where(duplicate[..., None], err[..., :1], err) ^ truth[None, ..., None]
    return np.concatenate([past[..., None], current[..., None], bits], -1)


def predict(mass, obs):
    keys = obs[..., 2:] @ np.array([4, 2, 1])
    signal = LIKELIHOOD[keys]
    old = periods.OLD.T[obs[..., 0]]
    now = periods.CURRENT.T[obs[..., 1]]
    pooled = periods.PAST.T[obs[..., 0]] * now
    weights = {"adapt": old * now, "pooled": pooled, "recent": now, "old": old}
    p = {}
    for k, w in weights.items():
        ll = np.einsum("...w,...wi->...i", w, signal)
        z = np.einsum("...i,...tiy->...ty", ll, mass)
        p[k] = z[..., 1] / z.sum(-1)
    return p


def summary(x):
    return {"mean": float(x.mean()), "interval": np.quantile(x, [0.025, 0.975]).tolist()}


def assess(actual, sim):
    gains = {k: v - sim["adapt"] for k, v in sim.items() if k != "adapt"}
    return {
        "single": {k: float(v) for k, v in actual.items()},
        "resampled": {k: summary(v) for k, v in sim.items()},
        "gains": {k: summary(v) | {"win": float((v > 0).mean())} for k, v in gains.items()},
        "winAll": float((np.min(list(gains.values()), axis=0) > 0).mean()),
        "meanBetter": all(v.mean() > 0 for v in gains.values()),
    }


def report():
    mass, truth, obs, _, x, y = worlds.data()
    original = predict(mass, obs)
    for k, j in (("adapt", 8), ("old", 0)):
        np.testing.assert_allclose(original[k], 2 * x[..., j + 1 : j + 8 : 2].sum(-1), rtol=0, atol=1e-12)
    actual = {k: ((v - y) ** 2).mean((-1, -2)) for k, v in original.items()}
    draws = generate(truth)
    losses = {k: np.empty((N, 2)) for k in original}
    for i in range(0, N, 32):
        for k, v in predict(mass, draws[i : i + 32]).items():
            losses[k][i : i + 32] = ((v - y) ** 2).mean((-1, -2))
    panels = {
        tag: assess({k: v[i] for k, v in actual.items()}, {k: v[:, i] for k, v in losses.items()})
        for i, tag in enumerate(("827", "848"))
    }
    raw = {"seed": SEED, "losses": {k: v.tolist() for k, v in losses.items()}}
    return {
        "run": 879,
        "simulated": True,
        "newTargets": 0,
        "heldTargets": 2048,
        "draws": N,
        "digest": periods.signed.digest(raw),
        "panels": panels,
    }, raw


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    results, raw = report()
    if args.output:
        worlds.b.fresh.write(args.output, raw)
    else:
        assert raw == worlds.b.fresh.read(worlds.ROOT / "rtm-autoresearch-879-losses.json.gz")
    worlds.b.decoder.print_report(results)
