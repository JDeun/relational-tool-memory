"""R1255–56. Equal-history stopping ceilings and all common scalar thresholds."""

import json

import numpy as np
import rtm_trust_windows_score as score
import torch

trial, b, digest = score.trial, score.b, score.digest
root = trial.root


def coupled(values, start):
    # Each twin must take the identical option in the common prefix or both wait.
    assert values.shape[0] == 2 and 0 <= start <= values.shape[2]
    common = values[:, :, :start].mean(0).max(initial=-np.inf)
    later = values[:, :, start:].max((1, 2), initial=-np.inf).mean()
    return max(common, later)


def scan(x, gain):
    assert (
        x.shape == gain.shape and np.isfinite(x).all() and x.min() >= 0 and x.max() < 1
    )
    # For >= comparisons, decisions are constant on (previous, current].
    cut = np.unique(np.r_[0.0, x[:, :-1].ravel(), 1.0])
    chosen = x[None] >= cut[:, None, None]
    chosen[:, :, -1] = True
    ix = chosen.argmax(2)
    value = gain[np.arange(len(x)), ix]
    means = value.mean(1)
    k = means.argmax()
    return {
        "thresholds": cut.tolist(),
        "means": means.tolist(),
        "policies": len(np.unique(ix, axis=0)),
        "max": float(means[k]),
        "cut": float(cut[k]),
        "best": ix[k].tolist(),
    }


def influence(x):
    pair = x.reshape(64, 2).mean(1)
    loo = (pair.sum() - pair) / 63
    return {
        "mean": float(pair.mean()),
        "min": float(loo.min()),
        "max": float(loo.max()),
        "argmin": int(loo.argmin()),
        "argmax": int(loo.argmax()),
        "above": int((loo >= 0.0005).sum()),
        "positive": int((loo > 0).sum()),
        "families": pair.reshape(2, 4, 8).mean((0, 2)).tolist(),
        "byPair": pair.tolist(),
    }


def report():
    doc = b.fresh.read(trial.choice.PATH)
    paths = b.fresh.read(trial.PATH)
    signed = b.fresh.read(trial.signed.PATH)
    original = b.fresh.read(trial.plan.PATH)
    assert digest(doc) == paths["choices"] == trial.signed.LOCK
    assert (
        digest(paths) == score.LOCK
        and digest(signed) == paths["observations"] == trial.LOCK
    )
    assert digest(original) == doc["source"]
    prior = json.loads((root / "rtm-autoresearch-1254-windows.json").read_bytes())
    assert prior["source"] == score.LOCK
    _, y, phase = trial.plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    z = np.array([p["active"]["joint"] for p in original["paths"]])
    loss, _ = score.measures(z, y, phase)
    rec = np.array([v["post"] for v in paths["entries"]])
    cost, _ = score.measures(rec, y[:, None, :], phase[:, None, :])
    masks = np.array([v["masks"] for v in paths["entries"]])
    gain = ((loss[:, None, None, :] - cost[:, None]) * masks).mean(-1)
    assert gain.shape == (128, 4, 8)
    gathers = {}
    for k in ("conflict", "risk_25", "value"):
        index = [v["pick"][k] for v in doc["entries"]]
        row = influence(gain[np.arange(128), 0, index])
        assert abs(row["mean"] - prior["arms"][k + "_persist"]["gain"]) < 1e-12
        gathers[k] = row
    ref = gathers["risk_25"]["mean"]
    stop = []
    for i, t in enumerate(original["firstDifference"]["active"]):
        a, c = doc["entries"][2 * i : 2 * i + 2]
        n = sum(step < t for step in a["steps"])
        assert (
            a["steps"][:n] == c["steps"][:n] and a["degraded"][:n] == c["degraded"][:n]
        )
        left, right = signed["entries"][2 * i : 2 * i + 2]
        assert left["answers"][:n] == right["answers"][:n]
        if n < 8:
            assert (
                a["steps"][n] == c["steps"][n] == t
                and a["degraded"][n] != c["degraded"][n]
            )
        stop.append(n)
    bounds = {}
    for size, k in ((1, "position"), (4, "positionAndMode")):
        g = gain[:, :size]
        values = [coupled(g[2 * i : 2 * i + 2], n) for i, n in enumerate(stop)]
        free = float(g.max((1, 2)).mean())
        assert abs(free - prior["upper"][k]) < 1e-12
        best = float(np.mean(values))
        assert ref - 1e-12 <= best <= free + 1e-12
        bounds[k] = {"max": best, "margin": best - ref, "loose": free, "byPair": values}
    scans = {}
    for key in ("risk", "value"):
        x = np.array([r[key] for r in doc["entries"]])
        row = scan(x, gain[:, 0])
        assert row["max"] <= bounds["position"]["max"] + 1e-12
        fixed = 0.25 if key == "risk" else 0.0005
        index = np.searchsorted(row["thresholds"], fixed)
        assert (
            abs(
                row["means"][index]
                - gathers["risk_25" if key == "risk" else "value"]["mean"]
            )
            < 1e-12
        )
        scans[key] = row | {"margin": row["max"] - ref}
    return {
        "runs": [1255, 1256],
        "source": score.LOCK,
        "newTargets": 0,
        "pairs": 64,
        "eligible": False,
        "common": stop,
        "influence": gathers,
        "bounds": bounds,
        "scan": scans,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
