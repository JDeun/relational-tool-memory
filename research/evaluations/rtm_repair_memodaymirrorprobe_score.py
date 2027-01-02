"""R9402. Utility and identifiability of a complementary eighth lookup."""

import numpy as np
import rtm_repair_memodaymirrorprobe_data as m
import rtm_repair_memodaymixfit_data as panel
from rtm_repair_memodayprobehistory_score import resample


def evaluate(bank, raw):
    labels = panel.pair.focus.labels(panel.read(9386)["index"]).reshape(16, 16, 2)
    scores = panel.read(9392)["scores"][:, [0, 1, 12]][:, :, :, 4]
    payoff = ((scores[..., None] > 0) == labels).sum(-2)
    truth = np.repeat(bank["truth"][:, :, None], 3, axis=2)
    sites = raw["order"][np.arange(128), bank["damage"]]
    truth[np.arange(128), :, 0, sites] *= -1
    actual = (truth[:, :, :, None, None] < 0).astype(int)
    chosen = (raw["sign"] < 0).astype(int)
    relation = (chosen == actual).sum(-1)
    hits = np.empty((2, 3, *relation.shape), np.int64)
    ctx = np.arange(32) % 16
    for i, j in np.ndindex(2, 3):
        hits[i, j] = payoff[i, j][chosen, ctx, actual].sum(-1)
    baseline = relation[..., 0]
    comparisons = np.column_stack(
        [(baseline[:, :, 1, 2] - baseline[:, :, 1, j]).mean(1) for j in (1, 3)]
        + [
            (baseline[:, :, 0, 2] - baseline[:, :, 0, 1]).mean(1),
            (baseline[..., 2] - baseline[..., 0]).mean((1, 2)),
        ]
    )
    draws = np.random.default_rng(940201).integers(128, size=(4096, 128))
    freq = np.stack([np.bincount(row, minlength=128) for row in draws])
    effect, ci = resample(comparisons, freq)
    restored = all(
        np.array_equal(raw[k][:, :, :, :, 0], raw[k][:, :, :, :, 2])
        for k in ("first", "sign", "code", "bit", "last")
    )
    same = all(
        np.array_equal(raw[k][:, :, 0, :, 0], raw[k][:, :, 2, :, 0])
        for k in ("first", "sign", "code", "bit", "last")
    )
    unchanged = np.array_equal(chosen[:, :, 0, 1, 0], chosen[:, :, 0, 2, 0])
    useful = (
        restored
        and same
        and unchanged
        and (effect[:2] >= 0.25).all()
        and (ci[:2, 0] > 0).all()
    )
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
    budget = us[2, 0] <= 1.25 * us[1, 0]
    replace = useful and budget and effect[3] >= 0.1 and ci[3, 0] > 0
    target = raw["last"][:, :, 1, 2, 0]
    reached = (target == sites[:, None]).sum(0)
    return {
        "truth": truth,
        "relation": relation,
        "hits": hits,
        "effect": effect,
        "ci": ci,
        "us": us,
        "reached": reached,
        "same": np.asarray(same),
        "unchanged": np.asarray(unchanged),
        "restored": np.asarray(restored),
        "useful": np.asarray(useful),
        "budget": np.asarray(budget),
        "replace": np.asarray(replace),
    }


def report():
    return {
        "run": 9402,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9386, 9392, 9400, 9401)],
        "seed": 940201,
        "layout": "Model (Qwen, Gemma), reader (inside, avgX, newOff), history, environment, cause, policy, phase. Complementary minus repeat and random under local staleness, minus repeat under true change, minus novel overall.",
    }, evaluate(m.read(9400), m.read(9401))


if __name__ == "__main__":
    m.io.save(m.file(9402, "score"), *report())
