"""R9406. Measure gains and harm separately for the two starting routes."""

import numpy as np
import rtm_repair_memodayblindmirror_data as m
import rtm_repair_memodaymixfit_data as panel
from rtm_repair_memodayprobehistory_score import resample


def effects(r):
    # Columns are the three symmetric single-fault contrasts, the harm
    # guard when the first code is sound, and all causes versus novel.
    rows = []
    for start, sound in ((0, 3), (4, 1)):
        current = r[..., start + 2]
        local = (current[:, :, 1] + current[:, :, 3]) / 2
        delta = [
            (local - (r[:, :, 1, start + j] + r[:, :, 3, start + j]) / 2).mean(1)
            for j in (1, 3, 0)
        ]
        delta.append((current[:, :, sound] - r[:, :, sound, start + 1]).mean(1))
        delta.append((current - r[..., start]).mean((1, 2)))
        rows.append(np.column_stack(delta))
    return np.stack([*rows, (rows[0] + rows[1]) / 2], axis=1)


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
    draws = np.random.default_rng(940601).integers(128, size=(4096, 128))
    freq = np.stack([np.bincount(row, minlength=128) for row in draws])
    effect, ci = resample(effects(relation[..., 0]), freq)
    restored = all(
        np.array_equal(raw[k][:, :, :, :, 0], raw[k][:, :, :, :, 2])
        for k in ("first", "sign", "code", "bit", "last")
    )
    equal = all(
        np.array_equal(chosen[:, :, cause, j + 1, 0], chosen[:, :, cause, j + 2, 0])
        for cause in (0, 2, 4)
        for j in (0, 4)
    )
    useful = (
        restored
        and equal
        and (effect[:2, :2] >= 0.15).all()
        and (ci[:2, :2, 0] > 0).all()
        and (ci[:2, 3, 0] >= -0.10).all()
    )
    wall = raw["wall"].reshape(-1, 8) / 1000
    us = np.stack(
        [
            wall.mean(0),
            np.median(wall, axis=0),
            np.quantile(wall, 0.95, axis=0),
            raw["cpu"].mean((0, 1, 2)) / 1000,
        ],
        -1,
    )
    budget = (us[[2, 6], 0] <= 1.25 * us[[1, 5], 0]).all()
    replace = (
        useful and budget and (effect[:2, 4] >= 0.1).all() and (ci[:2, 4, 0] > 0).all()
    )
    return {
        "truth": truth,
        "relation": relation,
        "hits": hits,
        "effect": effect,
        "ci": ci,
        "us": us,
        "equal": np.asarray(equal),
        "restored": np.asarray(restored),
        "useful": np.asarray(useful),
        "budget": np.asarray(budget),
        "replace": np.asarray(replace),
    }


def report():
    return {
        "run": 9406,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9386, 9392, 9404, 9405)],
        "seed": 940601,
        "layout": "Model (Qwen, Gemma), reader (inside, avgX, newOff), history, environment, cause, policy, phase. Effects for starting with code one, zero, or both averaged. Three single-fault contrasts versus same, random and novel, same when first sound, all vs novel.",
    }, evaluate(m.read(9404), m.read(9405))


if __name__ == "__main__":
    m.io.save(m.file(9406, "score"), *report())
