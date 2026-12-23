"""R9456. Replay ordered actions, transcript likelihoods and cost decisions."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaytwincache_data as m
from rtm_repair_memodaytwincache_audit import audit


def check(bank, raw, s):
    eq = np.testing.assert_array_equal
    keys = bank["keys"]
    route = bank["route"]
    eq(np.sort(keys), np.broadcast_to(np.sort(route), keys.shape))
    signs = np.where((keys == route[:, 1, None]) == bank["actions"], 1, -1)
    eq(bank["old"], np.where(signs.sum((1, 3)) >= 0, 1, -1))
    audit(bank, raw)
    assert raw["ns"].min() > 0 and raw["build"] > 0
    eq(np.sort(raw["schedule"]), np.broadcast_to(np.arange(5), raw["schedule"].shape))
    eq(raw["reply"][:, :, 0, 1, 0], raw["reply"][:, :, 1, 1, 0])
    predicted = bank["old"][:, None, None, None, :] * np.where(
        raw["prob"][:, :, :, 1] > 0.5, -1, 1
    )
    truth = bank["truth"][:, None, :, None, :]
    hits = (predicted == truth).sum(-1)
    eq(hits, s["hits"])
    eq(
        s["brier"],
        np.square(
            raw["prob"][:, :, :, 1] - (truth != bank["old"][:, None, None, None, :])
        ).sum(-1)
        / 32,
    )
    assert s["restored"]
    ev = np.array([[float(Fraction(x)) for x in row] for row in s["fractions"]])
    eq(ev, s["theory"])
    eq(ev[:, 0], np.full(3, 25.5))
    eq(ev[1], np.full(5, 25.5))
    assert ev[0, -1] >= max(ev[0, :-1])
    ids = np.random.default_rng(945501).integers(512, size=(4096, 512))
    for j, a in np.ndindex(2, 5):
        d = hits[:, j, :, a].mean(1) - hits[:, j, :, 0].mean(1)
        eq(s["gain"][j, a], d.mean())
        eq(s["ci"][j, a], np.percentile(d[ids].mean(1), [2.5, 97.5]))
        ns = raw["ns"][:, j, :, 1, a].reshape(-1, 2)
        np.testing.assert_allclose(
            s["cost"][j, a],
            np.array(
                [
                    ns[:, 0].mean(),
                    np.median(ns[:, 0]),
                    np.percentile(ns[:, 0], 95),
                    ns[:, 1].mean(),
                ]
            )
            / 1e3,
            rtol=0,
            atol=1e-8,
        )
        eq(s["rechecks"][j, a], raw["copy"][:, j, :, 1, a].sum() / 1024)
    expected = (
        (ev[[0, 2], -1] >= 26) & (s["gain"][:, -1] >= 0.5) & (s["ci"][:, -1, 0] > 0)
    )
    eq(expected, s["passed"])
    eq(s["universal"], expected.all())


def report():
    r = m.read(9455)
    check(m.read(9453), m.read(9454), r)
    return {
        "run": 9456,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9453, 9454, 9455)],
        "layout": "Independent replay and paired verification. Conditional pass by replica law.",
    }, {
        "reproduced": np.asarray(True),
        "passed": r["passed"],
        "universal": r["universal"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9456, "verify"), *report())
