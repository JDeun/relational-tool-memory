"""R9281. Fixed-budget trust, corroboration and restoration on fresh histories."""

import numpy as np
import rtm_repair_memodayconfirmfield_measure as m


def grade(raw):
    right = (raw["decision"] == raw["change"][..., None, :, 1]).sum(-1)
    by = right.mean(2)
    quarters = right.reshape(64, 4, 4, 16, 5).mean(3).swapaxes(2, 3)
    final = quarters[:, 2, :, -1]
    delta = np.column_stack(
        (
            by[:, 1, 2] - by[:, 1, 0],
            by[:, 0, 2] - by[:, 0, 0],
            by[:, 0, 2] - by[:, 0, 1],
            by[:, 1, 2] - by[:, 1, 1],
            final[:, 4] - final[:, 2],
            by[:, 1, 4] - by[:, 1, 2],
            by[:, 1, 3] - by[:, 1, 2],
            by[:, 0, 3] - by[:, 0, 2],
        )
    )
    ids = np.random.default_rng(928101).integers(64, size=(4096, 64))
    effect = delta.mean(0)
    ci = np.quantile(delta[ids].mean(1), [0.025, 0.975], axis=0).T
    adopt = (
        effect[0] >= 0.5
        and ci[0, 0] > 0
        and effect[1] >= -0.5
        and ci[2, 0] > 0
        and effect[3] >= -0.25
    )
    recover = effect[4] >= 0.25 and ci[4, 0] > 0 and effect[5] >= -0.25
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
        "run": 9281,
        "registration": m.REG,
        "sources": [m.PINS[9280]],
        "arms": m.ARMS,
        "regimes": m.prev.REGIMES,
        "seed": 928101,
        "layout": "Correct out of 16 by regime. Two vs fixed (permanent, retained), two vs one (retained, permanent), clipped vs two (recovery, permanent), balanced vs two (permanent, retained).",
    }, grade(m.read(9280))


if __name__ == "__main__":
    m.io.save(m.file(9281, "score"), *report())
