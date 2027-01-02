"""R9275. Compare four selective corrections and unbudgeted reference decisions."""

import numpy as np
import rtm_repair_memodayfieldshift_measure as m


def grade(raw):
    correct = (raw["decision"] == raw["change"][..., None, :, 1]).sum(-1)
    by = correct.mean(2)
    gain = by[:, :, 1:4] - by[:, :, :1]
    ids = np.random.default_rng(927601).integers(64, size=(4096, 64))
    ci = np.moveaxis(np.quantile(gain[ids].mean(1), [0.025, 0.975], axis=0), 0, -1)
    effect = gain.mean(0)
    wall = raw["wall"]
    if not (raw["calls"] == 2).all() or (wall <= 0).any() or (raw["cpu"] <= 0).any():
        raise ValueError("Unmatched query budgets or invalid clock")
    base = wall[:, 0].sum((0, 1))
    adopt = effect[0, 1] >= 0.5 and ci[0, 1, 0] > 0 and base[2] * 4 <= base[0] * 5
    candidate = adopt and (effect[1:, 1] >= -0.25).all()
    return {
        "hits": by.mean(0),
        "gain": effect,
        "ci": ci,
        "wallUs": wall.mean((0, 2)) / 1e3,
        "cpuUs": raw["cpu"].mean((0, 2)) / 1e3,
        "p95Us": np.quantile(wall, 0.95, axis=(0, 2)) / 1e3,
        "adopt": np.asarray(adopt),
        "candidate": np.asarray(candidate),
    }


def report():
    return {
        "run": 9275,
        "registration": m.REG,
        "sources": [m.PINS[9274]],
        "seed": 927601,
        "regimes": m.REGIMES,
        "arms": m.ARMS,
        "layout": "Correct second-field source decisions per 16, including 4 observed. Paired gains of first-change, uncertain and mixed over random. Timings include two SQLite calls and the decision.",
    }, grade(m.read(9274))


if __name__ == "__main__":
    m.io.save(m.file(9275, "score"), *report())
