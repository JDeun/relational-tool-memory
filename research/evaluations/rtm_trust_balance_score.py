"""R1199–1201. Distinguish empirical limits, conditional cause accuracy and tool loss."""

import json

import numpy as np
import rtm_age_active_score as prev
import rtm_monotone_limit as iso
import rtm_trust_balance as study
import torch

b, root = study.b, study.root
LOCK = "fb4a9701b53db1a46c0b075c953271a0a222af697168a5de96f4241d111b62ff"


def bounds(mass, y, phase, best):
    p, d, r, move = mass.T
    t = y - p + r * d
    w, gap = iso.solve(r, d, t)
    free = np.divide(t, d, out=r.copy(), where=d != 0).clip(0, 1)
    untied = np.where(move, free, r)
    oracle = np.where(np.isin(phase, [1, 2]), phase == 1, r)
    loss = ((p - y) ** 2).mean()

    def row(z, slack=0):
        l = float(((t - d * z) ** 2).mean())
        return {
            "brier": l,
            "gain": float(loss - l),
            "vsBest": float(best - l),
            "upper": float(best - l + slack + 1e-12),
        }

    items = {
        k: row(z) for k, z in (("free", free), ("untied", untied), ("actual", oracle))
    }
    items["monotone"] = row(w, gap)
    assert items["free"]["gain"] + 1e-12 >= max(v["gain"] for v in items.values())
    assert items["monotone"]["gain"] >= -1e-12
    return {
        "levels": len(np.unique(w)),
        "gap": gap,
        "eligible": int(move.sum()),
        "total": len(p),
        "methods": items,
    }


def compare(delta, paired):
    group = delta.reshape(64, -1).mean(1)
    rng = np.random.default_rng(120101)
    lo, hi = np.quantile(
        group[rng.integers(0, 64, (10000, 64))].mean(1), [0.025, 0.975]
    )
    by = delta.reshape((2, 4, -1) if paired else (4, -1))
    family = by.mean((0, 2) if paired else 1)
    avg = delta.mean()
    return {
        "gain": float(avg),
        "ci": [float(lo), float(hi)],
        "families": family.tolist(),
        "pass": bool(avg >= 0.0005 and lo > 0 and min(family) >= 0),
    }


def panel(name, mass, raw, controls, y, phase):
    paired = name == "pairs"
    p, d, r, move = mass.T
    np.testing.assert_allclose(p, controls["age_both"], rtol=0, atol=1e-12)
    active = np.isin(phase, [1, 2])
    target = (phase == 1).astype(float)

    def cause(z):
        return float(((z[active] - target[active]) ** 2).mean())

    costs = {k: (v - y) ** 2 for k, v in controls.items()}
    best = min(costs, key=lambda k: costs[k].mean())
    if paired:
        _, seen = prev.score.pairs.cal.reuse.paired.gap.visibility(
            phase.reshape(2, 4, 8, 2, 64)
        )
    added = {}
    forecasts = {}
    for k, (q, w) in raw.items():
        np.testing.assert_allclose(q, p + d * (w - r), rtol=0, atol=1e-12)
        np.testing.assert_array_equal(w[move == 0], r[move == 0])
        if paired:
            for v in (q, w):
                a, c = np.moveaxis(v.reshape(2, 4, 8, 2, 64), 3, 0)
                np.testing.assert_allclose(a[~seen], c[~seen], rtol=0, atol=1e-12)
        forecasts[k] = (q - y) ** 2
        if k not in study.old.MODELS:
            added[k] = forecasts[k]
    stats = {}
    for k, loss in forecasts.items():
        q, w = raw[k]
        direct = costs | {j: t for j, t in added.items() if k != j}
        ref = min(direct, key=lambda j: direct[j].mean())
        delta = (p - y) ** 2 - loss
        removed = compare(delta, paired)
        strong = compare(direct[ref] - loss, paired)
        stats[k] = {
            "cause": cause(w),
            "causeGain": cause(r) - cause(w),
            "brier": float(loss.mean()),
            "phases": [float(delta[phase == i].mean()) for i in range(5)],
            "changed": int((abs(w - r) > 1e-12).sum()),
            "removed": removed,
            "best": ref,
            "direct": strong,
            "pass": removed["pass"] and strong["pass"] and cause(w) < cause(r),
        }
    return {
        "base": float(costs["age_both"].mean()),
        "best": best,
        "bestBrier": float(costs[best].mean()),
        "cause": cause(r),
        "active": int(active.sum()),
        "activeEligible": int(move[active].sum()),
        "bounds": bounds(mass, y, phase, costs[best].mean()),
        "methods": stats,
    }


def report():
    raw = b.fresh.read(study.PATH)
    assert study.digest(raw) == LOCK and raw == study.prepare()
    iso.check()
    _, inputs, values = prev.controls()
    ref = json.loads((root / "rtm-autoresearch-1055-direct.json").read_bytes())
    assert ref["forecasts"] == prev.FROZEN
    _, z = study.encode(study.source()["held"]["x"])
    out = {}
    for name, idx in (("pairs", slice(None, 8192)), ("mixed", slice(8192, None))):
        v, y, phase = inputs[name]
        controls = {k: t.ravel() for k, t in (v | values[name]).items()}
        assert {
            k: float(((t - y.ravel()) ** 2).mean()) for k, t in controls.items()
        } == ref["tool"][name]["brier"]
        preds = {
            k: tuple(np.asarray(r[j])[idx] for j in ("tool", "weight"))
            for k, r in raw["outputs"].items()
        }
        out[name] = panel(name, z[idx], preds, controls, y.ravel(), phase.ravel())
    return {
        "run": [1199, 1200, 1201],
        "forecasts": LOCK,
        "controls": prev.FROZEN,
        "newTargets": 0,
        **out,
        "passed": {
            k: all(v["methods"][k]["pass"] for v in out.values())
            for k in ("balanced_bilinear", "olmo-1b")
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
