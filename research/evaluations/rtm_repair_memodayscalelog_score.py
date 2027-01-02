"""R9331. Compare cold load plus updates and updates alone in paired rounds."""

import numpy as np
import rtm_repair_memodayscalelog_data as m


def reference(bank):
    result = []
    for i, n in enumerate(bank["sizes"]):
        keys = bank["keys"][-n:]
        actions = bank["actions"][-n:].copy()
        series = []
        for j in range(9):
            if j:
                a = bank["addresses"][i, j - 1]
                r = bank["rows"][i, j - 1]
                actions[r, a] ^= 1
            vote = 2 * ((keys == bank["route"][:, 1, None]) * actions).sum(2) - 1
            series.append([vote.sum(0), vote[-8:].sum(0)])
        result.append(series)
    return np.asarray(result)


def grade(bank, raw):
    costs = np.stack([raw["wall"].sum(-1), raw["wall"][..., 1:].sum(-1)], axis=-1)
    sums = costs.sum(0)
    draws = np.random.default_rng(933101).integers(32, size=(4096, 32))
    dual = costs[draws].sum(1)
    saving = 1 - sums[:, 1] / sums[:, 0]
    bounds = np.quantile(
        1 - dual[:, :, 1] / dual[:, :, 0], [0.025, 0.975], axis=0
    ).transpose(1, 2, 0)
    sizes = raw["bytes"][0]
    exact = np.asarray(
        np.all(raw["totals"] == reference(bank)[None, :, None])
        and np.all(raw["bytes"] == sizes)
    )
    adopt = np.asarray(
        exact
        and np.all(sizes[:, 1] - sizes[:, 0] <= 512)
        and np.all(5 * sums[-1, 1] <= 4 * sums[-1, 0])
        and np.all(bounds[-1, :, 0] > 0)
    )
    return {
        "meanUs": raw["wall"].mean(0) / 1000,
        "p95Us": np.quantile(raw["wall"], 0.95, axis=0) / 1000,
        "cpuUs": raw["cpu"].mean(0) / 1000,
        "cycleUs": costs[..., 0].mean(0) / 1000,
        "updateUs": costs[..., 1].mean(0) / 1000,
        "bytes": sizes,
        "saving": saving,
        "ci": bounds,
        "exact": exact,
        "adopt": adopt,
    }


def report():
    return {
        "run": 9331,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9329, 9330)],
        "seed": 933101,
        "layout": "Retained NumPy bytes, times in microseconds. Fraction saved including initial ingest and for updates alone with paired round intervals.",
    }, grade(m.read(9329), m.read(9330))


if __name__ == "__main__":
    m.io.save(m.file(9331, "score"), *report())
