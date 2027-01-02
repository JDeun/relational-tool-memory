"""R9403. Independently grade predicate agreement, paired timing and restoration."""

import numpy as np
import rtm_repair_memodaymirrorprobe_data as m
from rtm_repair_memodayeighthvalue_verify import model_hits
from rtm_repair_memodaymirrorprobe_audit import check

eq = np.testing.assert_array_equal


def report():
    bank, raw, s = [m.read(n) for n in (9400, 9401, 9402)]
    check(bank, raw)
    truth = np.stack([bank["truth"].copy() for _ in range(3)], axis=2)
    for i in range(128):
        truth[i, :, 0, raw["order"][i, bank["damage"][i]]] *= -1
    eq(s["truth"], truth)
    actual = raw["sign"]
    r = 32 - np.count_nonzero(actual != truth[:, :, :, None, None], axis=-1)
    eq(s["relation"], r)
    hits = model_hits(actual.reshape(128, 18, 4, 3, 32), truth.reshape(128, 18, 32))
    eq(hits.reshape(2, 3, 128, 6, 3, 4, 3), s["hits"])
    eq(s["hits"][..., 0], s["hits"][..., 2])
    eq(actual[:, :, 0, 1, 0], actual[:, :, 0, 2, 0])
    for k in ("first", "bit", "sign", "last", "code"):
        eq(raw[k][:, :, 0, :, 0], raw[k][:, :, 2, :, 0])
        eq(raw[k][:, :, :, :, 0], raw[k][:, :, :, :, 2])
    eq([s["restored"], s["unchanged"], s["same"]], [True] * 3)
    # When a complementary query detects an inconsistent pair it locates the
    # fault exactly. Count these from physical replies, without using site IDs.
    opposite = raw["bit"][:, :, 1, 2, 0] != raw["bit"][:, :, 2, 2, 0]
    eq(s["reached"], opposite.sum(0))
    d = r[..., 2, 0]
    delta = np.stack(
        [(d[:, :, 1] - r[:, :, 1, j, 0]).sum(1) / 6 for j in (1, 3)]
        + [
            (d[:, :, 0] - r[:, :, 0, 1, 0]).sum(1) / 6,
            (d - r[..., 0, 0]).sum((1, 2)) / 18,
        ],
        axis=1,
    )
    draws = np.random.default_rng(940201).integers(128, size=(4096, 128))
    effects = delta.mean(0)
    intervals = np.percentile(delta[draws].mean(1), [2.5, 97.5], axis=0).T
    np.testing.assert_allclose(effects, s["effect"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(intervals, s["ci"], rtol=0, atol=1e-12)
    for j in range(4):
        wall = raw["wall"][..., j]
        us = (
            np.array(
                [
                    wall.mean(),
                    np.median(wall),
                    np.percentile(wall, 95),
                    raw["cpu"][..., j].mean(),
                ]
            )
            / 1000
        )
        np.testing.assert_allclose(us, s["us"][j], rtol=0, atol=1e-9)
    useful = effects[:2].min() >= 0.25 and intervals[:2, 0].min() > 0
    budget = 4 * raw["wall"][..., 2].sum() <= 5 * raw["wall"][..., 1].sum()
    eq(
        [s["useful"], s["budget"], s["replace"]],
        [
            useful,
            budget,
            useful and budget and effects[3] >= 0.1 and intervals[3, 0] > 0,
        ],
    )
    return {
        "run": 9403,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9386, 9392, 9400, 9401, 9402)],
        "layout": "Pre-repair observational equivalence, repair and rollback, independent decisions, model axes and resource gates.",
    }, {"reproduced": np.asarray(True), "useful": s["useful"], "replace": s["replace"]}


if __name__ == "__main__":
    m.io.save(m.file(9403, "verify"), *report())
