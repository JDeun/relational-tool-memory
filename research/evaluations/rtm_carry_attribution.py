"""R1584. Separate a change in the prior from a change in correction utility."""

import json

import numpy as np
import rtm_carry_onset_score as score
import torch

b, root, direct = score.b, score.root, score.direct
LOCK = "d85283b683a8ef8149f2eb4a03db7b489dbf0c3db4d0a8cd9e3573cbf5e69fe4"


def oracle(base, p, y, masks, ref):
    d = p - base
    assert np.all(np.stack(list(masks.values())).sum(0) == 1)
    mixed = base.copy()
    weights = {}
    gap = 0.0
    for name, mask in masks.items():
        if not mask.any():
            continue
        a = (d[mask] ** 2).sum()
        slope = (d[mask] * (y - base)[mask]).sum()
        w = float(np.clip(slope / a, 0, 1)) if a else 0.0
        weights[name] = w
        mixed[mask] += w * d[mask]
        gradient = 2 * ((y - mixed)[mask] * d[mask]).sum()
        gap += max(gradient, 0.0) - gradient * w
    err = (mixed - y) ** 2
    maximum = float(ref - err.mean() + gap / y.size + 1e-12)
    free = float(ref - np.minimum((base - y) ** 2, (p - y) ** 2).mean() + 1e-12)
    assert gap / y.size < 1e-10 and maximum <= free + 1e-12
    return {
        "weights": weights,
        "slack": float(gap / y.size + 1e-12),
        "upper": maximum,
        "unrestricted": free,
    }


def run():
    path = root / "rtm-autoresearch-1583-onset.json"
    assert b.decoder.sha256_file(path) == LOCK
    report = json.loads(path.read_bytes())
    prior = b.fresh.read(score.trial.review.PATH)
    after = b.fresh.read(score.trial.PATH)
    assert score.trial.review.prior.digest(prior) == score.trial.LOCK
    assert score.trial.review.prior.digest(after) == score.LOCK
    _, x, t, y, phase, _ = direct.load()
    _, new = score.trial.inputs()
    old = x[..., 1].sum(-1)
    weights = score.paired.draws()
    masks = {
        label + "_" + name: (phase == i) & sel[..., None]
        for i, name in enumerate(direct.phases.NAMES)
        for label, sel in (("matched", t), ("other", ~t))
    }
    scores = {}
    baseline = (old - y) ** 2 - (new - y) ** 2
    all_rows = np.ones_like(y, dtype=bool)
    for m, entry in report["models"].items():
        p = np.asarray(prior["models"][m]["predictions"]["review"])
        q = np.asarray(after["models"][m]["predictions"]["review"])
        keep = np.asarray(after["models"][m]["predictions"]["transfer"])
        previous = (old - y) ** 2 - (p - y) ** 2
        current = (new - y) ** 2 - (q - y) ** 2
        change = current - previous
        whole = (p - y) ** 2 - (q - y) ** 2
        remask = (keep - y) ** 2 - (q - y) ** 2
        np.testing.assert_allclose(whole, baseline + change, rtol=0, atol=1e-12)
        stats = {
            k: score.paired.estimate(delta, weights, all_rows)
            for k, delta in {
                "baseline": baseline,
                "oldEffect": previous,
                "newEffect": current,
                "change": change,
                "total": whole,
                "remask": remask,
            }.items()
        }
        assert (
            abs(
                stats["total"]["mean"]
                - entry["paired"]["retro_" + m + "_review"]["mean"]
            )
            < 1e-12
        )
        contribution = {
            k: {
                "n": int(sel.sum()),
                "conditional": float(current[sel].mean()),
                "contribution": float((current * sel).mean()),
                "changeContribution": float((change * sel).mean()),
            }
            for k, sel in masks.items()
        }
        assert (
            abs(sum(r["contribution"] for r in contribution.values()) - current.mean())
            < 1e-12
        )
        rows = {}
        for i, k in enumerate(direct.phases.IDS):
            ref = entry["panels"][k]
            assert abs(ref["gain"] - current[i].mean()) < 1e-12
            best = ref["brier"] + ref["margins"][ref["best"]]
            rows[k] = oracle(
                new[i], q[i], y[i], {name: v[i] for name, v in masks.items()}, best
            )
        scores[m] = {"stats": stats, "groups": contribution, "panels": rows}
    return {
        "run": 1584,
        "parent": LOCK,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": scores,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(run())
