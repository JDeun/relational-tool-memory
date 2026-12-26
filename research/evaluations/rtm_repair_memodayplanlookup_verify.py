"""R9415. Audit action tables, query traces, score changes and measured cost."""

import numpy as np
import rtm_repair_memodayplanlookup_data as m
from rtm_repair_memodayeighthvalue_verify import model_hits
from rtm_repair_memodayplanlookup_audit import check_trace

eq = np.testing.assert_array_equal


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def report():
    bank, plan, raw, s = [m.read(n) for n in range(9411, 9415)]
    check_trace(bank, plan, raw)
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
    draws = np.random.default_rng(941401).integers(128, size=(4096, 128))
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
    assert raw["buildNs"].shape == (2,) and raw["buildNs"].min() > 0
    close(s["build"], raw["buildNs"] / (128 * 1e3))
    for j, k in enumerate(("wall", "cpu")):
        for idx, reuse in enumerate((1, 30)):
            close(
                s["cost"][idx, j],
                (raw[k][..., 3].sum() + raw["buildNs"][j] * (30 // reuse)) / 3_840_000,
            )
    eq(s["bytes"], 128 * (8 * 2 * 32 * 8 + 1))
    useful = (
        s["effect"][:2].min() >= 0.25
        and s["ci"][:2, 0].min() > 0
        and s["bounds"][:, 0].min() >= -0.50
    )
    allocation = s["effect"][2] >= 0.1 and s["ci"][2, 0] > 0
    budget = (
        4 * (raw["buildNs"][0] + raw["wall"][..., 3].sum())
        <= 5 * raw["wall"][..., 1].sum()
    )
    eq(
        [s["useful"], s["allocation"], s["budget"], s["adopt"]],
        [useful, allocation, budget, useful and allocation and budget],
    )
    return {
        "run": 9415,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9386, 9392, 9411, 9412, 9413, 9414)],
        "layout": "Reconstructed all SQL observations and decisions, enumerated four full priors, checked model recounts and individual adoption gates.",
    }, {
        "reproduced": np.asarray(True),
        **{k: s[k] for k in ("useful", "allocation", "budget", "adopt")},
    }


if __name__ == "__main__":
    m.io.save(m.file(9415, "verify"), *report())
