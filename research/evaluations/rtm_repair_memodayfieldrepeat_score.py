"""R9287. Compare paired losses and gains in a fresh cohort and each quarter."""

import numpy as np
import rtm_repair_memodayfieldrepeat_measure as m


def rules(effect, ci):
    e = effect[:, :8].reshape(5, 2, 4)
    lo = ci[:, :8, 0].reshape(5, 2, 4)
    adopt = (
        (e[..., 0] >= 0.5)
        & (lo[..., 0] > 0)
        & (e[..., 1] >= -0.5)
        & (lo[..., 2] > 0)
        & (e[..., 3] >= -0.25)
    )
    return {
        "adopt": adopt,
        "robust": adopt & (lo[..., 1] >= -0.5) & (lo[..., 3] >= -0.25),
        "replicated": adopt[0] & (adopt[1:].sum(0) >= 3),
        "recover": (effect[:, 8] >= 0.25) & (ci[:, 8, 0] > 0) & (effect[:, 9] >= -0.25),
    }


def grade(raw, seed=928701):
    if (
        not (raw["calls"] == 2).all()
        or (raw["wall"] <= 0).any()
        or (raw["cpu"] <= 0).any()
    ):
        raise ValueError("Unmatched probes or clocks")
    right = (raw["decision"] == raw["change"][..., None, :, 1]).sum(-1)
    by = right.mean(2)
    final = right[:, 2, -16:].mean(1)
    contrasts = []
    for arm in (2, 3):
        contrasts.extend(
            [
                by[:, 1, arm] - by[:, 1, 0],
                by[:, 0, arm] - by[:, 0, 0],
                by[:, 0, arm] - by[:, 0, 1],
                by[:, 1, arm] - by[:, 1, 1],
            ]
        )
    delta = np.column_stack(
        [*contrasts, final[:, 4] - final[:, 2], by[:, 1, 4] - by[:, 1, 2]]
    )
    rng = np.random.default_rng(seed)
    hits, effects, bounds = [], [], []
    for group in [slice(None), *(slice(i, i + 64) for i in range(0, 256, 64))]:
        paired = delta[group]
        ids = rng.integers(len(paired), size=(4096, len(paired)))
        hits.append(by[group].mean(0))
        effects.append(paired.mean(0))
        bounds.append(np.quantile(paired[ids].mean(1), [0.025, 0.975], axis=0).T)
    effect, ci = np.stack(effects), np.stack(bounds)
    return {
        "hits": np.stack(hits),
        "effect": effect,
        "ci": ci,
        "wallUs": raw["wall"].mean((0, 2)) / 1000,
        "cpuUs": raw["cpu"].mean((0, 2)) / 1000,
        "p95Us": np.quantile(raw["wall"], 0.95, axis=(0, 2)) / 1000,
        **rules(effect, ci),
    }


def report():
    return {
        "run": 9287,
        "registration": m.REG,
        "sources": [m.PINS[9286]],
        "arms": m.base.ARMS,
        "regimes": m.base.prev.REGIMES,
        "seed": 928701,
        "layout": "Overall then four blocks. For two, then balanced, vs fixed (permanent, retained), vs one (retained, permanent). Last two compare clipped vs two (recovery, permanent).",
    }, grade(m.read(9286))


if __name__ == "__main__":
    m.io.save(m.file(9287, "score"), *report())
