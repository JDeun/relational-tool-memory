"""R9419. Independent prior expansion, SQLite traces, timings and resampled gates."""

import numpy as np
import rtm_repair_memodaycompact_data as m
from rtm_repair_memodaycompact_audit import check
from rtm_repair_memodayeighthvalue_verify import model_hits

eq = np.testing.assert_array_equal


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def report():
    bank, raw, s = [m.read(n) for n in range(9416, 9419)]
    check(bank, raw)
    truth = np.stack([bank["truth"].copy() for _ in range(5)], axis=2)
    for i in range(128):
        truth[i, :, 0, raw["order"][i, bank["damage"][i]]] *= -1
    eq(s["truth"], truth)
    a = raw["sign"]
    r = 32 - np.count_nonzero(a != truth[:, :, :, None, None], axis=-1)
    eq(s["relation"], r)
    hits = model_hits(a.reshape(128, 30, 4, 3, 32), truth.reshape(128, 30, 32))
    eq(hits.reshape(2, 3, 128, 6, 5, 4, 3), s["hits"])
    eq(s["hits"][..., 0], s["hits"][..., 2])
    eq(s["restored"], True)
    counts = r[..., 0]
    contrast = counts[:, :, :, 3:] - counts[..., :3]
    delta = contrast.sum((1, 2)) / 30
    worlds = contrast[:, :, :, 1].sum(2) / 5
    draws = np.random.default_rng(941801).integers(128, size=(4096, 128))
    for data, name, interval in ((delta, "effect", "ci"), (worlds, "world", "bounds")):
        close(s[name], data.mean(0))
        close(s[interval], np.percentile(data[draws].mean(1), [2.5, 97.5], axis=0).T)
    for j in range(4):
        t = raw["wall"][..., j]
        close(
            s["us"][j],
            np.array(
                [
                    t.mean(),
                    np.median(t),
                    np.percentile(t, 95),
                    raw["cpu"][..., j].mean(),
                ]
            )
            / 1000,
        )
    eq(s["hits"][..., 2, :], s["hits"][..., 3, :])
    eq(s["same"], True)
    eq(raw["buildOrder"], np.random.default_rng(941702).integers(2, size=128))
    for key in ("prep", "wall", "cpu"):
        if raw[key].min() <= 0:
            raise ValueError("Invalid timing")
    prep = raw["prep"]
    close(s["setup"], prep.mean(0) / 1000)
    for k, name in enumerate(("wall", "cpu")):
        work = raw[name].sum((1, 2))
        shared = prep[:, 0, k, None].repeat(4, axis=1)
        shared[:, 2:] += prep[:, 1:, k]
        for idx, uses in enumerate((1, 30)):
            total = work + (30 // uses) * shared
            close(s["cost"][idx, :, k], total.mean(0) / 30000)
        if k == 0:
            pair = total[draws].sum(1)
            overall = total.sum(0)
            for j in range(3):
                close(s["ratio"][j], overall[3] / overall[j])
                close(
                    s["interval"][j],
                    np.percentile(pair[:, 3] / pair[:, j], [2.5, 97.5]),
                )
            for j in (0, 1):
                saved = (work[:, j] - work[:, 3]).sum()
                setup = prep[:, 2, 0].sum() * 30
                eq(
                    s["breakEven"][j],
                    -1 if saved <= 0 else (setup + saved - 1) // saved,
                )
    eq(s["bytes"], 1024)
    useful = (
        s["effect"][:2].min() >= 0.25
        and s["ci"][:2, 0].min() > 0
        and s["bounds"][:, 0].min() >= -0.50
    )
    budget = all(
        max(s["ratio"][j], s["interval"][j, 1]) <= limit
        for j, limit in [(0, 1.25), (2, 0.5)]
    )
    eq([s["useful"], s["budget"]], [useful, budget])
    return {
        "run": 9419,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9386, 9392, 9416, 9417, 9418)],
        "layout": "All 128 histories, all 256 observation words, all sites and all 15,360 live decisions plus repair and rollback. Separate accuracy and implementation gates.",
    }, {
        "reproduced": np.asarray(True),
        **{k: s[k] for k in ("useful", "same", "budget")},
    }


if __name__ == "__main__":
    m.io.save(m.file(9419, "verify"), *report())
