"""R3489–3496. Account for the influential history without changing any scores."""

import json

import numpy as np
import rtm_carry_online_budget_deletion as prior
import torch

seal = prior.seal
trial = prior.prior.audit.trial
SOURCE = seal.SEAL.with_name("rtm-autoresearch-3488-deletion.json")
INDEX = 77
PHASES = ("ordinary", "change", "fault", "afterChange", "afterFault")
NAMES = ("twentyMinusFull", "internalMinusDirect", "internalRefresh", "directRefresh")


def schedule(doc, y, phase, flips, t):
    p, q = doc["one"][t], doc["two"][t]
    w = doc["prob"][t]
    error = doc["error"][t]
    target = y[:, None]
    delta = q - p
    margin = (q - target) ** 2 - (p + 0.2 * delta - target) ** 2
    effect = margin.mean(-1)
    start = INDEX // 32 * 32
    ids = np.arange(start, start + 32)
    keep = ids[ids != INDEX]
    a = (delta**2).mean(-1)
    b = (2 * (target - p) * delta).mean(-1)
    raw = np.stack((a, b))
    all_groups = np.array(
        [
            prior.reassign(error[i : i + 32], raw[:, i : i + 32])
            for i in range(0, 256, 32)
        ]
    )
    total = all_groups.mean(0)
    np.testing.assert_allclose(
        prior.margin(total), (effect * w).sum() / 256, atol=1e-15, rtol=0
    )
    remaining = prior.reassign(error[keep], raw[:, keep])
    reduced = total + (remaining - all_groups[start // 32]) / 8
    own = (effect[INDEX] * w[INDEX]).sum() / 256
    others = (effect[keep] * w[keep]).sum()
    denom = others * (1 / 32 - 1 / 31) / 8
    reassigned = (others / 31 - prior.margin(remaining)) / 8
    diff = prior.margin(total) - prior.margin(reduced)
    assert abs(diff - own - denom - reassigned) < 1e-15
    step = doc["steps"][INDEX]
    after = np.arange(64) >= step[6]
    changed = (flips[INDEX] >> 5) & 1
    # Hold uses the trust rate at reply time with the current predictive inputs.
    values = []
    for initial, updated in zip(
        doc["first"][:, :, t], doc["last"][:, :, t], strict=True
    ):
        full = seal.forecasts(doc, t, initial, updated)[:, INDEX]
        held = p[INDEX] + initial[1, INDEX, :, None] * delta[INDEX]
        cost = (full - y[INDEX]) ** 2
        values.append(
            np.stack(
                (
                    cost[8] - cost[9],
                    cost[1] - cost[0],
                    cost[6] - cost[0],
                    (held - y[INDEX]) ** 2 - cost[1],
                )
            )
        )
    gain = np.mean(values, axis=0) * w[INDEX, :, None] / (256 * 64)
    assert abs(gain[0].sum() - own) < 1e-15
    cells = {}
    for j, name in enumerate(PHASES):
        for event, kind in enumerate(("confirmed", "corrected")):
            for late, label in enumerate(("before", "after")):
                mask = (
                    (phase[INDEX] == j) & (after == late) & (changed[:, None] == event)
                )
                cells[f"{name}/{kind}/{label}"] = gain[:, mask].sum(-1).tolist()
    np.testing.assert_allclose(
        np.sum(list(cells.values()), 0), gain.sum((1, 2)), rtol=0, atol=1e-15
    )
    return {
        "own": float(own),
        "denominator": float(denom),
        "reassigned": float(reassigned),
        "difference": float(diff),
        "total": total.tolist(),
        "reduced": reduced.tolist(),
        "assignment": float(w[INDEX].sum()),
        "cells": cells,
        "impact": gain.sum((1, 2)).tolist(),
    }


def report():
    assert (
        seal.sha(SOURCE)
        == "7dd797735f80df06db60135d808cfb9e4d7beda56390d7eaced450944c59dc4e"
    )
    ref = json.loads(SOURCE.read_text())["runs"]["3456"]
    assert ref["changed"] == [INDEX]
    items, key, doc = seal.load()
    primary = json.loads(prior.prior.audit.PATH.read_text())
    assert (
        primary["seal"] == key and seal.sha(prior.prior.audit.PATH) == prior.prior.PRIOR
    )
    raw = []
    for item in items:
        v = item["version"]
        file = seal.target(v)
        assert primary["sources"][str(v)] == seal.sha(file)
        raw.append(trial.decode(item, seal.panel.b.fresh.read(file), key))
    y, phase = map(np.concatenate, zip(*raw, strict=True))
    with np.load(seal.data.PATH) as f:
        z = [schedule(doc, y, phase, f["flips"], t) for t in range(2)]
    reduced = np.mean([v["reduced"] for v in z], axis=0)
    total = np.mean([v["total"] for v in z], axis=0)
    err = max(
        abs(reduced - ref["deleted"][INDEX]).max(),
        abs(prior.margin(total) - ref["margin"]),
    )
    assert err < 1e-15 and prior.margin(reduced) < 0 < prior.margin(total)
    avg = {
        k: float(np.mean([r[k] for r in z]))
        for k in ("own", "difference", "denominator", "reassigned")
    }
    fault = float(
        np.mean(
            [
                sum(row[0] for k, row in r["cells"].items() if k.startswith("fault/"))
                for r in z
            ]
        )
    )
    return {
        "run": 3496,
        "source": seal.sha(SOURCE),
        "history": INDEX,
        "cohort": items[INDEX // 32]["version"],
        "steps": doc["steps"][INDEX].tolist(),
        "phaseCounts": dict(
            zip(PHASES, np.bincount(phase[INDEX], minlength=5).tolist(), strict=True)
        ),
        "phases": phase[INDEX].tolist(),
        "methods": NAMES,
        "rows": dict(zip(seal.SCHEDULES, z, strict=True)),
        "average": avg,
        "fault": fault,
        "margin": float(prior.margin(total)),
        "without": float(prior.margin(reduced)),
        "forecast": [avg["own"] > avg["difference"] * 0.5, fault > avg["own"] * 0.5],
        "maxError": float(err),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
