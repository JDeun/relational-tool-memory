"""R1008. Split changes in record trust into common and distinguishing prediction errors."""

import numpy as np
import rtm_record_pair_score as score
import torch


def split(error):
    a, b = np.moveaxis(error, -2, 0)
    common = ((a + b) / 2) ** 2
    gap = ((a - b) / 2) ** 2
    np.testing.assert_allclose(common + gap, (error**2).mean(-2), atol=1e-12, rtol=0)
    return common, gap


def contrast(p, ref, y, masks):
    a, c = split(p - y)
    b, d = split(ref - y)
    different = y[..., 0, :] != y[..., 1, :]
    delta = b - a + d - c
    np.testing.assert_allclose(
        delta, ((ref - y) ** 2 - (p - y) ** 2).mean(-2), atol=1e-12, rtol=0
    )

    def row(mask):
        same = float(((d - c) * ~different)[mask].mean())
        unequal = float(((d - c) * different)[mask].mean())
        gap = float((d - c)[mask].mean())
        assert abs(gap - same - unequal) < 1e-12
        return {
            "pairs": int(mask.sum()),
            "unequal": int((mask & different).sum()),
            "gain": float(delta[mask].mean()),
            "common": float((b - a)[mask].mean()),
            "gap": gap,
            "sameContribution": same,
            "unequalContribution": unequal,
        }

    return {k: row(v) for k, v in masks.items() if v.any()}


def visibility(phase):
    trial = score.trial
    entries, _ = trial.load()
    cuts = []
    for i, v in enumerate(trial.versions):
        if i % 8 >= 4:
            continue
        left, right = entries[str(v)], entries[str(v + 4)]
        for g in np.flatnonzero(left["matched"]):
            cuts.append(
                trial.plan.paths.divergence(left["cells"][g], right["cells"][g]).min()
            )
    visible = np.arange(64) >= np.array(cuts).reshape(2, 4, 8, 1)
    first = phase[..., 0, :]
    changed = np.isin(first, [1, 2])
    groups = {
        "before": first == 0,
        "hidden": changed & ~visible,
        "revealed": changed & visible,
        "returned": first >= 3,
    }
    assert np.all(np.stack(list(groups.values())).sum(0) == 1)
    return groups | {"changed": changed, "all": np.ones_like(visible)}, visible


def report():
    _, key, p, _, y, phase = score.inputs()
    masks, visible = visibility(phase)
    for v in p.values():
        np.testing.assert_allclose(
            v[..., 0, :][~visible], v[..., 1, :][~visible], atol=1e-12, rtol=0
        )
    results = {
        k: contrast(p["bilinear"], p[k], y, masks) for k in ("apply", "ignore", "soft")
    }
    return {
        "run": 1008,
        "forecasts": key,
        "heldTargets": 8192,
        "newTargets": 0,
        "vs": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    score.b.decoder.print_report(report())
