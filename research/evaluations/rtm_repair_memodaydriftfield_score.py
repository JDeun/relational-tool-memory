"""R9278. Test whether controlled exploration repays the missed uncertainty probe."""

import numpy as np
import rtm_repair_memodaydriftfield_measure as m


def grade(raw):
    right = (raw["decision"] == raw["change"][..., None, :, 1]).sum(-1)
    by = right.mean(2)
    quarters = right.reshape(64, 4, 4, 16, 5).mean(3).swapaxes(2, 3)
    final = quarters[:, 2, :, -1]
    delta = np.column_stack(
        (
            by[:, 1, 3] - by[:, 1, 0],
            by[:, 0, 3] - by[:, 0, 0],
            final[:, 4] - final[:, 3],
            by[:, 1, 4] - by[:, 1, 3],
            by[:, 1, 3] - by[:, 1, 2],
            by[:, 3, 3] - by[:, 3, 0],
        )
    )
    ids = np.random.default_rng(927801).integers(64, size=(4096, 64))
    effect = delta.mean(0)
    ci = np.quantile(delta[ids].mean(1), [0.025, 0.975], axis=0).T
    adopt = effect[0] >= 0.5 and ci[0, 0] > 0 and effect[1] >= -0.5
    recover = effect[2] >= 0.25 and ci[2, 0] > 0 and effect[3] >= -0.25
    if (
        not (raw["calls"] == 2).all()
        or (raw["wall"] <= 0).any()
        or (raw["cpu"] <= 0).any()
    ):
        raise ValueError("Unmatched probes or clocks")
    return {
        "hits": by.mean(0),
        "quarter": quarters.mean(0),
        "effect": effect,
        "ci": ci,
        "wallUs": raw["wall"].mean((0, 2)) / 1000,
        "cpuUs": raw["cpu"].mean((0, 2)) / 1000,
        "p95Us": np.quantile(raw["wall"], 0.95, axis=(0, 2)) / 1000,
        "adopt": np.asarray(adopt),
        "recover": np.asarray(recover),
    }


def report():
    return {
        "run": 9278,
        "registration": m.REG,
        "sources": [m.PINS[9277]],
        "arms": m.ARMS,
        "regimes": m.REGIMES,
        "seed": 927801,
        "layout": "Correct sources out of 16. Effects cumulative vs uncertain (permanent, retained), hazard vs cumulative (transient last quarter, permanent), cumulative vs mixed fixed (permanent), cumulative vs uncertain (independent). Clocks include evidence and update.",
    }, grade(m.read(9277))


if __name__ == "__main__":
    m.io.save(m.file(9278, "score"), *report())
