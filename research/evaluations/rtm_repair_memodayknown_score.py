"""R9504. Score the eight-query policies with both worlds paired per history."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodayknown_theory as m


def paired(stale):
    # Average twins first, then draw the same histories for every contrast.
    means = stale.mean(2)
    delta = means[..., :1] - means[..., 1:]
    n = len(means)
    draw = np.random.default_rng(950401).integers(n, size=(4096, n))
    weights = np.stack([np.bincount(row, minlength=n) for row in draw])
    samples = (weights @ delta.reshape(n, -1)).reshape(4096, 3, 2) / n
    ci = np.quantile(samples, [0.025, 0.975], axis=0)
    return means.mean(0), delta.mean(0), np.moveaxis(ci, 0, -1)


def gates(theory_gain, gain, ci, restored):
    threshold = np.array([0.01, 0.5])
    adaptive, useful = (
        restored
        & (theory_gain >= threshold)
        & (gain[0] >= threshold)
        & (ci[0, :, 0] > 0)
    )
    return useful, adaptive, useful & (gain[1:, 1] >= -0.1).all()


def evaluate(theory, bank, raw):
    old = bank["old"]
    prob = raw["prob"]
    shape = (len(old), 3, 2, 4, 3)
    if (
        old.shape != (len(old), 32)
        or bank["truth"].shape != (len(old), 2, 32)
        or not all(np.isin(bank[k], (-1, 1)).all() for k in ("old", "truth"))
        or prob.shape != (*shape, 32)
        or not ((0 <= prob) & (prob <= 1)).all()
        or raw["ns"].shape != (*shape, 2)
        or not (raw["ns"] > 0).all()
        or any(raw[k].shape != (*shape, 8) for k in ("site", "reply"))
    ):
        raise ValueError("Invalid directions, probabilities or eight-read measurements")
    flip = (bank["truth"] != old[:, None])[:, None, :, None, None, :]
    hits = ((prob > 0.5) == flip).sum(-1, dtype=np.int16)
    mean, gain, ci = paired(hits[:, :, :, 1])
    restored = all(
        np.array_equal(a[:, :, :, :2], a[:, :, :, 2:])
        for a in (raw["site"], raw["reply"], prob, hits)
    )
    values = [Fraction(x) for x in theory["exact"]]
    theory_gain = np.array(
        [float(values[-1] - values[i]) for i in (int(theory["best"]), 0)]
    )
    useful, adaptive, robust = gates(theory_gain, gain, ci, restored)
    axes = (0, 2)
    wall, cpu = np.moveaxis(raw["ns"][:, :, :, 1], -1, 0) / 1e3
    cost = np.stack(
        [
            wall.mean(axes),
            np.median(wall, axis=axes),
            np.percentile(wall, 95, axis=axes),
            cpu.mean(axes),
        ],
        axis=-1,
    )
    return {
        "hits": hits,
        "mean": mean,
        "brier": ((prob[:, :, :, 1] - flip[:, :, :, 0]) ** 2).mean((0, 2, 4)),
        "refs": (raw["site"][:, :, :, 1] >= 32).sum(-1).mean(axes),
        "cost": cost,
        "gain": gain,
        "ci": ci,
        # Match the published subtraction of R9501 floating point scores.
        "theoryGain": np.array(
            [float(values[-1]) - float(values[i]) for i in (int(theory["best"]), 0)]
        ),
        "restored": np.asarray(restored),
        "useful": np.asarray(useful),
        "adaptive": np.asarray(adaptive),
        "robust": np.asarray(robust),
    }


def report():
    return {
        "run": 9504,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9501, 9502, 9503)],
        "scenarios": m.SCENARIOS,
        "policies": ("adaptive", "bestFixed", "targets"),
        "seed": 950401,
        "layout": (
            "Hits per 32 sites by history, scenario, twin, phase and policy. "
            "Other statistics use stale phase only. Mean hits, Brier, reference "
            "count and cost by scenario and policy. Cost in microseconds for "
            "eight reads with mean, median and p95 wall then mean CPU. Gains "
            "subtract best fixed and targets-only from adaptive in that order. "
            "Theory uses matched errors. Paired percentile intervals resample "
            "4096 sets of histories after averaging twins."
        ),
    }, evaluate(m.read(9501), m.read(9502), m.read(9503))


if __name__ == "__main__":
    m.io.save(m.file(9504, "score"), *report())
