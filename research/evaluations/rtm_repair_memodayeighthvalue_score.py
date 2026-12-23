"""R9398. Grade eighth-query utility, response repair and model predictions."""

import numpy as np
import rtm_repair_memodayeighthvalue_fit as m
import rtm_repair_memodaymixfit_data as panel
from rtm_repair_memodayprobehistory_score import resample


def extend(bank, raw):
    signs = raw["sign"][:, :, [0, 1, 2, 1, 1]].copy()
    for i in range(128):
        _, old, now = m.rank(bank["totals"][i], bank["tie"][i])
        masks = np.stack((np.arange(32) < 16, raw["group"][i]))
        for w, arm in np.ndindex(6, 3):
            transient = raw["probe"][i, w, 1, arm]
            repaired = np.where(transient != 0, bank["truth"][i, w], 0)
            signs[i, w, 3, arm] = m.decide(repaired, old, now, masks)
            signs[i, w, 4, arm] = m.decide(transient, old, now, masks)
    return signs


def grade(bank, raw):
    signs = extend(bank, raw)
    truth = bank["truth"][:, :, None, None]
    relation = (signs == truth).sum(-1)
    labels = panel.pair.focus.labels(panel.read(9386)["index"]).reshape(16, 16, 2)
    scores = panel.read(9392)["scores"][:, [0, 1, 12], :, 4]
    table = ((scores[..., None] > 0) == labels).sum(-2)
    hits = table[
        :, :, (signs < 0).astype(int), np.arange(32) % 16, (truth < 0).astype(int)
    ].sum(-1)
    strict = relation[..., 1]
    change = relation[..., 2] - strict
    gain = relation[..., 2] - relation[..., 0]
    oracle = relation[..., :2].max(-1) - strict
    primary = np.column_stack(
        [
            change[:, 1:3, :3].mean((1, 2)),
            change[:, [0, 5], 1].mean(1),
            gain[:, [0, 5], 1].mean(1),
            oracle[:, 1:3, :3].mean((1, 2)),
            oracle[:, :, :3].mean((1, 2)),
        ]
    )
    draws = np.random.default_rng(939801).integers(128, size=(4096, 128))
    freq = np.stack([np.bincount(row, minlength=128) for row in draws])
    effect, ci = resample(primary, freq)
    difference, bounds = resample(change[:, :, :3], freq)
    again = raw["last"] != raw["order"][:, None, None, None, 7]
    fault = raw["order"][np.arange(128), raw["damage"]]
    found = (
        again
        & (raw["last"] == fault[:, None, None, None])
        & (np.arange(3)[None, None, :, None] != 0)
    )
    restored = np.array_equal(signs[:, :, 4], signs[:, :, 1]) and np.array_equal(
        hits[:, :, :, :, 4], hits[:, :, :, :, 1]
    )
    accept = (
        restored
        and effect[0] >= 0.10
        and ci[0, 0] > 0
        and ci[1, 0] >= -0.10
        and effect[2] >= 0.25
        and ci[2, 0] > 0
        and bounds[..., 0].min() >= -0.5
    )
    wall = raw["wall"].reshape(-1, 3) / 1e3
    cpu = raw["cpu"].reshape(-1, 3) / 1e3
    us = np.stack(
        [
            wall.mean(0),
            np.median(wall, axis=0),
            np.quantile(wall, 0.95, axis=0),
            cpu.mean(0),
        ],
        -1,
    )
    return {
        "sign": signs,
        "relation": relation,
        "hits": hits,
        "effect": effect,
        "ci": ci,
        "change": difference,
        "bounds": bounds,
        "again": again.sum(0),
        "found": found.sum(0),
        "us": us,
        "restored": np.asarray(restored),
        "accept": np.asarray(accept),
        "within": np.asarray(us[2, 0] <= 1.25 * us[1, 0]),
    }


def report():
    return {
        "run": 9398,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9386, 9392, 9396, 9397)],
        "seed": 939801,
        "layout": "Relation hits then frozen model hits by model, reader, history, world, phase and action. Primary effects vs strict on independent/reassigned, vs strict then new on transient old/institution. Last two are oracle gains over strict. Wall mean, p50, p95, CPU mean in microseconds.",
    }, grade(m.read(9396), m.read(9397))


if __name__ == "__main__":
    m.io.save(m.file(9398, "score"), *report())
