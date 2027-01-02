"""R9407. Recount both code orientations and all paired comparisons."""

import numpy as np
import rtm_repair_memodayblindmirror_data as m
from rtm_repair_memodayblindmirror_audit import check
from rtm_repair_memodayeighthvalue_verify import model_hits

eq = np.testing.assert_array_equal


def report():
    bank, raw, s = [m.read(n) for n in (9404, 9405, 9406)]
    check(bank, raw)
    truth = np.stack([bank["truth"].copy() for _ in range(5)], axis=2)
    for i in range(128):
        truth[i, :, 0, raw["order"][i, bank["damage"][i]]] *= -1
    eq(s["truth"], truth)
    a = raw["sign"]
    r = 32 - np.count_nonzero(a != truth[:, :, :, None, None], axis=-1)
    eq(s["relation"], r)
    hits = model_hits(a.reshape(128, 30, 8, 3, 32), truth.reshape(128, 30, 32))
    eq(hits.reshape(2, 3, 128, 6, 5, 8, 3), s["hits"])
    eq(s["hits"][..., 0], s["hits"][..., 2])
    eq(a[..., :4, :, :], a[:, :, [0, 3, 2, 1, 4]][..., 4:, :, :])
    eq(s["equal"], True)
    eq(s["restored"], True)
    delta = np.zeros((128, 3, 5))
    for group in (0, 1):
        offset = 4 * group
        for cause in (0, 2, 4):
            eq(a[:, :, cause, offset + 1, 0], a[:, :, cause, offset + 2, 0])
        counts = r[:, :, :, offset : offset + 4, 0].sum(axis=1)
        diff = counts[:, :, 2, None] - counts
        delta[:, group, :3] = diff[:, [1, 3]].sum(1)[:, [1, 3, 0]] / 12
        delta[:, group, 3] = diff[:, 3 - 2 * group, 1] / 6
        delta[:, group, 4] = diff[:, :, 0].sum(-1) / 30
    delta[:, 2] = delta[:, :2].mean(axis=1)
    draws = np.random.default_rng(940601).integers(128, size=(4096, 128))
    means = delta.mean(0)
    bounds = np.percentile(delta[draws].mean(1), [2.5, 97.5], axis=0).transpose(1, 2, 0)
    np.testing.assert_allclose(s["effect"], means, atol=1e-12, rtol=0)
    np.testing.assert_allclose(s["ci"], bounds, atol=1e-12, rtol=0)
    for j in range(8):
        t = raw["wall"][..., j]
        us = (
            np.array(
                [
                    t.mean(),
                    np.median(t),
                    np.percentile(t, 95),
                    raw["cpu"][..., j].mean(),
                ]
            )
            / 1e3
        )
        np.testing.assert_allclose(us, s["us"][j], rtol=0, atol=1e-9)
    limited = (
        means[:2, :2].min() >= 0.15
        and bounds[:2, :2, 0].min() > 0
        and bounds[:2, 3, 0].min() >= -0.10
    )
    budget = all(
        4 * raw["wall"][..., j + 1].sum() <= 5 * raw["wall"][..., j].sum()
        for j in (1, 5)
    )
    overall = (
        limited and budget and means[:2, 4].min() >= 0.1 and bounds[:2, 4, 0].min() > 0
    )
    eq([s["useful"], s["budget"], s["replace"]], [limited, budget, overall])
    return {
        "run": 9407,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9386, 9392, 9404, 9405, 9406)],
        "layout": "Both starting codes and all policies, pre-repair, fixed observations during repair and rollback, quality and time gates.",
    }, {"reproduced": np.asarray(True), "useful": s["useful"], "replace": s["replace"]}


if __name__ == "__main__":
    m.io.save(m.file(9407, "verify"), *report())
