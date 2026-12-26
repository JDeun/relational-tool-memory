"""R1406. Sensitivity to marginal linkage prevalence, holding forecasts fixed."""

import json
from itertools import product

import numpy as np
import rtm_trust_unique_trial as trial
import torch

REFS = ("ignore", "force", "half")
KEY = "ec01b3b01e0177f044f1a709d3df606f9836fcb8c9d33f0ede9c082dc3d49a1e"
HEAD = "9eb8704db6bf12281c0eaada5540715afb21d9ef"


def interval(endpoints):
    # Columns are gains at prevalence zero and one.
    rows = np.asarray(endpoints, float).reshape(-1, 2)
    assert len(rows) > 0 and np.isfinite(rows).all()
    lo, hi = 0.0, 1.0
    for a, b in rows:
        if max(a, b) < 0:
            return None
        if a < 0:
            lo = max(lo, -a / (b - a))
        elif b < 0:
            hi = min(hi, a / (a - b))
    if lo > hi:
        return None
    mid = (lo + hi) / 2
    strict = hi > lo and (rows @ np.array([1 - mid, mid]) > 0).all()
    return {"range": [float(lo), float(hi)], "strictInterior": bool(strict)}


def draws():
    picks = np.array(list(product(range(3), repeat=4)))
    count = np.hstack((2 - picks, picks)) / 8
    prob = ((1 + (picks == 1).astype(int)) / 4).prod(axis=1)
    assert prob.sum() == 1 and count.shape == (81, 8)
    assert np.all(count[:, :4] + count[:, 4:] == 0.25)
    np.testing.assert_array_equal(prob @ count, np.full(8, 1 / 8))
    return count, prob


def stable(rows):
    assert rows.shape == (8, 3, 2)
    count, prob = draws()
    gains = (count @ rows.reshape(8, -1)).reshape(81, 3, 2)
    grid = np.arange(1001) / 1000
    ok = (gains @ np.stack([1 - grid, grid]) > 0).all(1)
    mass = prob @ ok
    edges = np.diff(np.r_[0, (mass >= 0.95).astype(int), 0])
    intervals = grid[
        np.stack([np.where(edges == 1)[0], np.where(edges == -1)[0] - 1], 1)
    ]
    return {
        "ranges": intervals.tolist(),
        "atHalf": float(mass[500]),
        "max": float(mass.max()),
    }


def panel(y, m, pred, main, ref):
    assert m.shape == (8, 16) and (m.sum(1) == 8).all()
    diffs = np.stack(
        [(pred[r] - y) ** 2 - (pred[main] - y) ** 2 for r in REFS], axis=-1
    )
    assert diffs.shape == (8, 16, 64, 3)
    result = {}
    for label, sl in (
        ("all", slice(None)),
        ("early", slice(8)),
        ("later", slice(8, None)),
    ):
        by_history = diffs[:, :, sl, :].mean(2)
        rows = np.stack(
            [by_history[mask].reshape(8, 8, 3).mean(1) for mask in (~m, m)], axis=-1
        )
        avg = rows.mean(0)
        np.testing.assert_allclose(
            avg.mean(1), by_history.mean((0, 1)), rtol=0, atol=1e-12
        )
        if label == "all":
            expected = [ref["brier"][r] - ref["brier"][main] for r in REFS]
            np.testing.assert_allclose(avg.mean(1), expected, rtol=0, atol=1e-12)
        families = rows.reshape(2, 4, 3, 2).mean(0)
        result[label] = {
            "mean": interval(avg),
            "byFamily": [interval(v) for v in families],
            "allFamilies": interval(families),
            "allDomains": interval(rows),
            "bootstrap": stable(rows),
            "endpoints": avg.tolist(),
            "domains": rows.tolist(),
        }
    return result


def report():
    doc = json.loads((trial.root / "rtm-autoresearch-1381-trial.json").read_bytes())
    items, forecasts, arms, key = trial.load()
    assert key == KEY == doc["commitment"] and doc["publication"] == HEAD
    trial.verify.publication([trial.SEAL, *trial.files()], HEAD)
    rows, flags = [], []
    for item, p in zip(items, forecasts, strict=True):
        v = item["version"]
        path = trial.target(v)
        assert trial.sha(path) == doc["targets"][str(v)]
        arc = trial.b.fresh.read(path)
        assert arc["publication"] == HEAD
        rows.append(trial.decode(item, p, arc, key)[0])
        with trial.fresh.active(v):
            flags.append(list(trial.panel.assigned(v, item["data"], verify=True)))
    y, m = np.stack(rows), np.asarray(flags, bool)
    summary = {}
    for main in ("posterior", "interaction"):
        panels = {}
        for label, start in (("usual", 0), ("shifted", 8)):
            sl = slice(start, start + 8)
            panels[label] = panel(
                y[sl],
                m[sl],
                {k: p[sl] for k, p in arms.items()},
                main,
                doc["panels"][label],
            )
        common = {
            k: interval([v[k]["endpoints"] for v in panels.values()])
            for k in ("all", "early", "later")
        }
        summary[main] = {"panels": panels, "joint": common}
    return {
        "run": 1406,
        "trial": trial.digest(doc),
        "newTargets": 0,
        "comparators": list(REFS),
        "endpoints": ["unlinked", "linked"],
        "results": summary,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.b.decoder.print_report(report())
