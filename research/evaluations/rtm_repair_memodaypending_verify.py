"""R8802. Independently audit release windows, coverage and paired intervals."""

import numpy as np
import rtm_repair_memodaypending_data as data
from rtm_repair_memodaypending_check import check


def audit(public, logs, truth, score, seed):
    counts = check(public, logs, truth)
    eq = np.testing.assert_array_equal
    raw = np.stack([logs["choice"] == truth["source"], logs["calls"], logs["use"]])
    totals = np.stack([raw[:, :, i : i + 48].sum((2, 3, 4)) for i in (0, 48)])
    eq(totals, score["totals"])
    eq(
        score["triggers"],
        np.stack([logs["trigger"][:, i : i + 48].sum((1, 2)) for i in (0, 48)]),
    )
    phases = np.zeros((2, 2, 4, 3, 7), int)
    episodes = np.zeros((2, 2), int)
    recovered = np.zeros((48, 128), bool)
    for i, r in enumerate(truth["regime"]):
        for t in (32, 64, 96):
            old, new = r[t - 1], r[t]
            if old == 3 and new < 2:
                d = 1
                if i < 48:
                    recovered[i, t : t + 8] = True
            elif old < 2 and new == 3:
                d = 0
            else:
                continue
            episodes[i // 48, d] += 1
            for z, (a, b) in enumerate(((0, 4), (4, 8), (8, 16), (16, 32))):
                phases[i // 48, d, z] += raw[:, :, i, t + a : t + b].sum((2, 3))
    eq(episodes, score["episodes"])
    eq(phases, score["phases"])
    n = recovered.sum(1) * 8
    hits = (raw[0, :, :48] * recovered[:, :, None]).sum((2, 3))
    freq = np.stack(
        [
            np.bincount(v, minlength=48)
            for v in np.random.default_rng(seed).integers(48, size=(4096, 48))
        ]
    )
    for i in range(2):
        diffs = hits[i + 5] - hits[[i + 1, i + 3]]
        ci = np.percentile((diffs @ freq.T) / (freq @ n), [2.5, 97.5], axis=1).T
        np.testing.assert_allclose(score["interval"][i], ci)
        np.testing.assert_allclose(score["delta"][i], diffs.sum(1) / n.sum())
        eq(score["signalPass"][i], ci[:, 0].min() > 0)
        valid = (totals[:, 0, 5 + i] > totals[:, 0, 1 + i]) & (
            totals[:, 1, 5 + i] <= totals[:, 1, 1 + i]
        )
        eq(score["adopt"][:, i], valid)
        eq(score["pass"][i], valid.all() and ci[:, 0].min() > 0)
    return {
        "counts": counts,
        "opportunities": np.asarray(n.sum()),
        "pass": score["pass"],
    }


def report():
    items = list(map(data.read, range(8798, 8802)))
    rows = [
        audit(*(data.row(x, i) for x in items), seed)
        for i, seed in enumerate((879097, 879897))
    ]
    return {
        "run": 8802,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8798, 8802)],
        "layout": "Audit strict outstanding count, provisional readings and per-window gates.",
    }, data.pack(rows)


if __name__ == "__main__":
    data.io.save(data.file(8802, "verify"), *report())
