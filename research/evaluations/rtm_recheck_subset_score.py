"""R928. Compare causal path selection and an explicitly unattainable outcome bound."""

import numpy as np
import rtm_recheck_subset as subset
import torch

robust, trial, b, p = subset.robust, subset.trial, subset.b, subset.p
check = robust.learn.score.check


def endpoints(first, second, both):
    lo, hi = np.minimum(first, second), np.maximum(first, second)
    return np.clip(both, lo, hi), lo, hi


def load():
    doc = b.fresh.read(subset.RAW)
    lock, rows, ref, archive = robust.prepare()
    assert doc["run"] == 928 and lock["source"] == doc["source"]
    assert [v["version"] for v in doc["sets"]] == [
        *subset.audit.VERSIONS,
        *subset.fresh.inputs.VERSIONS,
    ]
    assert ref["value"].tolist() == doc["choice"]
    cells = [v for s in doc["sets"] for v in s["cells"]]
    a = np.array([v["paths"] for v in cells])
    assert (
        a.shape == (512, 4, 64)
        and np.isfinite(a).all()
        and 0 <= a.min() <= a.max() <= 1
    )
    step = np.array([v["steps"] for v in cells])
    scheduled = np.array([v["steps"] for v in rows])
    np.testing.assert_array_equal(
        step, np.take_along_axis(scheduled, np.asarray(p.PAIRS)[ref["value"]], axis=1)
    )
    original = np.array(
        [[v["none"], v["p"][k]] for v, k in zip(rows, ref["value"], strict=True)]
    )
    drift = np.abs(a[:, [0, 3]] - original).max((1, 2))
    np.testing.assert_array_equal(drift, [v["maxDrift"] for v in cells])
    assert drift.max() <= 1e-10
    return (
        trial.digest(doc),
        a.reshape(4, 128, 4, 64),
        step.reshape(4, 128, 2),
        archive,
        float(drift.max()),
    )


def report():
    key, a, step, archive, drift = load()
    none, first, second, both = np.moveaxis(a, 2, 0)
    clipped, lo, hi = endpoints(first, second, both)
    late = np.arange(64) >= step[..., 1, None]
    early = np.arange(64) < step[..., 0, None]
    for u, v, mask in (
        (both, first, ~late),
        (second, none, ~late),
        (first, none, early),
        (clipped, both, ~late),
    ):
        np.testing.assert_array_equal(u[mask], v[mask])
    product = (first - none) * (second - none)
    masks = {
        "same": late & (product > 0),
        "opposite": late & (product < 0),
        "unchanged": late & (product == 0),
        "beforeSecond": ~late,
    }
    assert (sum(masks.values()) == 1).all()
    matched, y, phase, novel = robust.labels(archive)
    assert np.isin(y, [0, 1]).all()
    best = np.where(y, hi, lo)
    scores = {
        "none": none,
        "first": first,
        "second": second,
        "both": both,
        "clipped": clipped,
        "mean": (first + second) / 2,
        "oracle": best,
    }
    loss = {k: (v - y) ** 2 for k, v in scores.items()}
    for k in ("first", "second", "clipped", "mean"):
        assert (loss[k] >= loss["oracle"] - 1e-14).all()
    delta = loss["both"] - loss["clipped"]
    result = {}
    for i, k in enumerate(("827", "848", "886", "923")):
        row = check.compare(delta[i])
        bank = {n: float(v[i].mean()) for n, v in loss.items()}
        row.update(
            brier=bank,
            novel=float(delta[i, novel[i, :, 0].astype(bool)].mean()),
            matched=float(delta[i, matched[i, :, 0].astype(bool)].mean()),
            phases={
                n: float(delta[i, phase[i] == j].mean())
                for j, n in enumerate(check.phases.NAMES)
            },
            ceiling=bank["both"] - bank["oracle"],
        )
        parts = {}
        for name, mask in masks.items():
            m = mask[i]
            parts[name] = {
                "requests": int(m.sum()),
                "adjusted": int(((both[i] != clipped[i]) & m).sum()),
                "gain": float(delta[i, m].mean()) if m.any() else None,
                "totalContribution": float(delta[i, m].sum() / 8192),
            }
        assert (
            abs(sum(r["totalContribution"] for r in parts.values()) - row["gain"])
            < 1e-12
        )
        row["groups"] = parts
        row["pass"] = (
            row["pass"]
            and row["gain"] >= 0.0005
            and min(row["novel"], row["phases"]["inspectionFault"]) >= 0
            and bank["clipped"] < min(bank[n] for n in ("first", "second", "mean"))
        )
        result[k] = row
    return {
        "run": 928,
        "heldTargets": 32768,
        "newTargets": 0,
        "inputs": key,
        "maxDrift": drift,
        "panels": result,
        "pass": all(v["pass"] for v in result.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
