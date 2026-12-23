"""R9414. Separate posterior decoding, allocation and construction costs."""

import numpy as np
import rtm_repair_memodaymixfit_data as panel
import rtm_repair_memodayplanlookup_data as m
from rtm_repair_memodayprobehistory_score import resample


def evaluate(bank, plan, raw):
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
    draws = np.random.default_rng(941401).integers(128, size=(4096, 128))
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
    allocation = (effect[2] >= 0.10) and ci[2, 0] > 0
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
    build = raw["buildNs"] / 128000
    cost = us[3, [0, 3]] + build / np.array([[1], [30]])
    size = plan["total"][0].nbytes + plan["action"][0].nbytes
    budget = cost[1, 0] <= 1.25 * us[1, 0]
    return {
        "truth": truth,
        "relation": relation,
        "hits": hits,
        "effect": effect,
        "ci": ci,
        "world": world,
        "bounds": bounds,
        "us": us,
        "build": build,
        "cost": cost,
        "bytes": np.asarray(size),
        "restored": np.asarray(restored),
        "useful": np.asarray(useful),
        "allocation": np.asarray(allocation),
        "budget": np.asarray(budget),
        "adopt": np.asarray(useful and allocation and budget),
    }


def report():
    return {
        "run": 9414,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9386, 9392, 9411, 9412, 9413)],
        "seed": 941401,
        "layout": "Hits by backbone, reader (inside, avgX, newOff), history, environment, cause, policy, phase. Planned minus original new, original mirror and posterior new. World effects vs mirror. Lookup mean, median, p95 and CPU us. Build per history and planned cost with one or thirty uses in wall and CPU us. Extra action and total array bytes per history.",
    }, evaluate(m.read(9411), m.read(9412), m.read(9413))


if __name__ == "__main__":
    m.io.save(m.file(9414, "score"), *report())
