"""R9418. Cost of exact sign compression at fixed observations."""

import numpy as np
import rtm_repair_memodaycompact_data as m
import rtm_repair_memodaymixfit_data as panel
from rtm_repair_memodayprobehistory_score import resample


def evaluate(bank, raw):
    labels = panel.pair.focus.labels(panel.read(9386)["index"]).reshape(16, 16, 2)
    scores = panel.read(9392)["scores"][:, [0, 1, 12]][:, :, :, 4]
    payoff = ((scores[..., None] > 0) == labels).sum(-2)
    truth = np.repeat(bank["truth"][:, :, None], 5, axis=2)
    sites = raw["order"][np.arange(128), bank["damage"]]
    truth[np.arange(128), :, 0, sites] *= -1
    actual = (truth[:, :, :, None, None] < 0).astype(int)
    chosen = (raw["sign"] < 0).astype(int)
    relation = (chosen == actual).sum(-1)
    hits = np.empty((2, 3, *relation.shape), np.int64)
    ctx = np.arange(32) % 16
    for i, j in np.ndindex(2, 3):
        hits[i, j] = payoff[i, j][chosen, ctx, actual].sum(-1)
    draws = np.random.default_rng(941801).integers(128, size=(4096, 128))
    freq = np.stack([np.bincount(row, minlength=128) for row in draws])
    d = relation[..., 3, 0, None] - relation[..., :3, 0]
    effect, ci = resample(d.mean((1, 2)), freq)
    world, bounds = resample(d[..., 1].mean(2), freq)
    restored = all(
        np.array_equal(raw[k][..., 0, :], raw[k][..., 2, :]) for k in ("first", "sign")
    ) and all(
        np.array_equal(raw[k][..., 0], raw[k][..., 2]) for k in ("code", "bit", "last")
    )
    useful = (
        restored
        and (effect[:2] >= 0.25).all()
        and (ci[:2, 0] > 0).all()
        and (bounds[:, 0] >= -0.50).all()
    )
    same = np.array_equal(
        raw["sign"][..., 2, :, :], raw["sign"][..., 3, :, :]
    ) and np.array_equal(hits[..., 2, :], hits[..., 3, :])
    wall = raw["wall"].reshape(-1, 4) / 1000
    us = np.stack(
        [
            wall.mean(0),
            np.median(wall, axis=0),
            np.quantile(wall, 0.95, axis=0),
            raw["cpu"].mean((0, 1, 2)) / 1000,
        ],
        -1,
    )
    lookup = np.stack((raw["wall"], raw["cpu"]), -1).mean((1, 2)) / 1e3
    prep = raw["prep"] / 1e3
    setup = np.tile(prep[:, 0:1], (1, 4, 1))
    setup[:, 2:] += prep[:, 1:]
    per = np.stack([lookup + setup / k for k in (1, 30)])
    cost = per.mean(1)
    pair = per[1, :, :, 0]
    sampled = freq @ pair
    ratio = cost[1, 3, 0] / cost[1, :3, 0]
    interval = np.quantile(
        sampled[:, 3, None] / sampled[:, :3], [0.025, 0.975], axis=0
    ).T
    save = us[:2, 0] - us[3, 0]
    threshold = np.array(
        [int(np.ceil(prep[:, 2, 0].mean() / gap)) if gap > 0 else -1 for gap in save]
    )
    size = raw["packed"][0].nbytes
    limits = np.array([1.25, 0.5])
    budget = (
        restored
        and same
        and size <= 1024
        and (ratio[[0, 2]] <= limits).all()
        and (interval[[0, 2], 1] <= limits).all()
    )
    return {
        "truth": truth,
        "relation": relation,
        "hits": hits,
        "effect": effect,
        "ci": ci,
        "world": world,
        "bounds": bounds,
        "us": us,
        "setup": prep.mean(0),
        "cost": cost,
        "ratio": ratio,
        "interval": interval,
        "breakEven": threshold,
        "bytes": np.asarray(size),
        "restored": np.asarray(restored),
        "same": np.asarray(same),
        "useful": np.asarray(useful),
        "budget": np.asarray(budget),
    }


def report():
    return {
        "run": 9418,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9386, 9392, 9416, 9417)],
        "seed": 941801,
        "layout": "Model, reader, history, world, cause, policy, phase. Effects and 30-use time ratios of packed vs original new, mirror, full new. World effects vs mirror. Query mean, median, p95, mean CPU in us. Prep and cost with one and thirty uses in wall and CPU us. Mean-cost break-even counts vs original new and mirror, -1 for no finite crossover.",
    }, evaluate(m.read(9416), m.read(9417))


if __name__ == "__main__":
    m.io.save(m.file(9418, "score"), *report())
