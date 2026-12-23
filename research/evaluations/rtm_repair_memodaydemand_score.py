"""R9164. Demand-weighted outcomes at identical nine-observation budgets."""

import numpy as np
import rtm_repair_memodaydemand_data as data
import rtm_repair_memodayquerysign_data as source


def grade(obs, ref, labels):
    truth = ref["direction"][0, :, :, None] * (2 * labels - 1) > 0
    known = (ref["pred"][0] == truth).reshape(9, 2, 32, 8).sum((1, 3))
    miss = obs["decision"] != obs["change"][..., None, :]
    weights = obs["weight"][:, 0].astype(float) / 2
    if weights.shape != (64, 32) or np.any(weights.sum(1) != 32):
        raise ValueError("Invalid 32-site normalization")
    errors = np.einsum("ijklm,im->ijkl", miss, weights)
    # Pool by site across the 64 maps before applying per-site action counts.
    count = miss.sum(2) / 64
    hits = (weights @ known.T)[:, None, None, :] + (
        count * weights[:, None, None, :]
    ) @ (16 - 2 * known).T
    e = errors[:, :3].mean((1, 2))
    internal = hits[:, :3, :, 0].mean(1)
    diff = np.column_stack(
        [
            e[:, 1] - e[:, 2],
            e[:, 3] - e[:, 2],
            internal[:, 2] - internal[:, 1],
            e[:, 4] - e[:, 1],
        ]
    )
    point = diff.mean(0)
    draw = np.random.default_rng(916405).integers(64, size=(4096, 64))
    ci = np.quantile(diff[draw].mean(1), [0.025, 0.975], axis=0).T
    passed = point >= [0.05, 0.02, 1, 0.05]
    passed[3] = point[3] > 0.05
    return {
        "errors": errors,
        "hits": hits,
        "point": point,
        "ci": ci,
        "passed": passed & (ci[:, 0] > 0),
    }


def report():
    return {
        "run": 9164,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9155, 9159, 9163)],
        "policies": data.ARMS,
        "arms": source.ARMS,
        "seed": 916405,
        "layout": "Weighted wrong sites per map and mean correct actions per layout, regime, strategy, model path. Contrasts: error reduction vs uniform, vs local, internal action gain vs uniform, harm from stale weights. Equal mass on first three regimes.",
    }, grade(data.read(9163), source.read(9159), source.labels())


if __name__ == "__main__":
    data.io.save(data.file(9164, "score"), *report())
