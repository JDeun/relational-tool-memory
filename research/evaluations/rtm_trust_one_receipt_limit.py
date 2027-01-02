"""R1467. Exhaust all threshold intervals, respecting inclusive stopping and ties."""

import argparse
import json

import numpy as np
import rtm_trust_one_receipt_score as grade
import torch

trial, plan, b, digest = grade.trial, grade.plan, grade.b, grade.digest
REF = trial.root / "rtm-autoresearch-1466-receipt.json"


def table(y, base, sides, flags):
    n, h = y.shape
    assert (
        base.shape == (n, h) and sides.shape == (n, h, 2, 2) and flags.shape == (n, 2)
    )
    p = np.where(flags[:, None, :], sides[..., 1], sides[..., 0])
    before = np.cumsum((base - y) ** 2, axis=1)
    after = np.cumsum(((p - y[..., None]) ** 2)[:, ::-1], axis=1)[:, ::-1]
    result = (after + np.pad(before[:, :-1], ((0, 0), (1, 0)))[..., None]) / h
    assert result.shape == (n, h, 2)
    return result


def sweep(v, cost):
    # A threshold above every value stops at h-1. Descend through all records.
    assert v.shape == cost.shape and np.isfinite(v).all() and v.min() >= 0
    n, h, _ = v.shape
    side = v.argmax(2)
    values = v.max(2)
    earlier = np.maximum.accumulate(values, axis=1)
    is_record = values > np.pad(
        earlier[:, :-1], ((0, 0), (1, 0)), constant_values=-np.inf
    )
    changes = {}
    initial = 0.0
    for i in range(n):
        last = h - 1
        initial += cost[i, last, side[i, last]]
        for j in np.flatnonzero(is_record[i, :-1])[::-1]:
            step = float(values[i, j])
            delta = cost[i, j, side[i, j]] - cost[i, last, side[i, last]]
            changes[step] = changes.get(step, 0.0) + delta
            last = j
    keys = np.array(
        [np.nextafter(float(values.max()), np.inf), *sorted(changes, reverse=True)]
    )
    scores = np.cumsum([initial, *[changes[t] for t in keys[1:]]]) / n
    assert np.all(np.diff(keys) < 0) and (h == 1 or keys[-1] == np.min(values[:, 0]))
    return keys, scores


def at(curve, threshold):
    keys, scores = curve
    return scores[
        np.maximum(0, np.searchsorted(-keys, -np.asarray(threshold), side="right") - 1)
    ]


def best(curve):
    x, y = curve
    i = int(y.argmin())
    return {"threshold": float(x[i]), "brier": float(y[i]), "intervals": len(x)}


def shared(curves, targets):
    grid = np.unique(np.concatenate([c[0] for c in curves]))
    gains = np.stack(
        [target - at(c, grid) for c, target in zip(curves, targets, strict=True)]
    )
    worst = gains.min(0)
    idx = int(worst.argmax())
    return {
        "threshold": float(grid[idx]),
        "worstGain": float(worst[idx]),
        "gains": gains[:, idx].tolist(),
        "intervals": len(grid),
    }


def analyze(v, cost, ref):
    n = len(cost)
    rows = np.arange(n)
    k, main = plan.PRIMARY, plan.LIMIT
    curves = {name: sweep(v[name], cost) for name in (k, "off")}
    expected = ref["brier"]
    for name, threshold, key in [
        (k, main, k),
        ("off", main, "off"),
        *[("off", q, f"threshold_{q:g}") for q in plan.OTHER],
    ]:
        assert abs(at(curves[name], threshold) - expected[key]) < 1e-12
    for j, name in enumerate(("always_a", "always_b")):
        assert abs(cost[:, 0, j].mean() - expected[name]) < 1e-12
    for i in plan.FIXED:
        choice = v["off"][:, i].argmax(1)
        assert abs(cost[rows, i, choice].mean() - expected[f"fixed_{i}"]) < 1e-12
    choices = {
        name: val for name, val in expected.items() if name not in ("none", "both", k)
    }
    name = min(choices, key=choices.get)
    fitted, direct = best(curves[k]), best(curves["off"])
    target = min(choices[name], direct["brier"])
    ids = cost.reshape(n, -1).argmin(1)
    oracle = float(cost.reshape(n, -1).min(1).mean())
    assert oracle <= min(target, fitted["brier"]) + 1e-12
    fixed = min(float(cost[:, i, j].mean()) for i in range(64) for j in range(2))
    return (
        {
            "control": name,
            "controlBrier": choices[name],
            "threshold": fitted,
            "direct": direct,
            "bestVsFixedControls": choices[name] - fitted["brier"],
            "bestVsAll": target - fitted["brier"],
            "perHistoryOracle": oracle,
            "oracleGain": target - oracle,
            "bestConstant": fixed,
            "oracleAtZero": int((ids // 2 == 0).sum()),
            "oracleSteps": (ids // 2).tolist(),
            "oracleRecords": (ids % 2).tolist(),
        },
        curves[k],
        target,
    )


def report(head):
    ref = json.loads(REF.read_bytes())
    assert ref["publication"] == head
    doc, arms, flags, choices = grade.inputs(head)
    assert digest(doc) == ref["answers"]
    frozen = b.fresh.read(plan.PATH)
    net = b.fresh.read(plan.fit.PATH)
    source = b.fresh.read(plan.fit.four.PATH)["held"]
    w, p = [np.array(source[k]) for k in ("mass", "forecast")]
    values, base, sides = plan.controls(net, w, p, frozen["signals"])
    _, _, y, _, linked = grade.previous.load()
    np.testing.assert_array_equal(linked.ravel(), flags[:, 0])
    cost = table(y.reshape(256, 64), base, sides, flags)
    panels, curves, targets = {}, [], []
    for label, start in (("usual", 0), ("shifted", 128)):
        sl = slice(start, start + 128)
        r = ref["panels"][label]
        for k, q in choices.items():
            v = cost[np.arange(256), q[:, 0], q[:, 1]]
            np.testing.assert_allclose(
                v, ((arms[k] - y.reshape(256, 64)) ** 2).mean(1), atol=1e-12, rtol=0
            )
            assert abs(v[sl].mean() - r["brier"][k]) < 1e-12
        assert abs(r["brier"]["coin"] - cost[sl, 0].mean()) < 1e-12
        row, c, target = analyze({k: v[sl] for k, v in values.items()}, cost[sl], r)
        panels[label] = row
        curves.append(c)
        targets.append(target)
    return {
        "run": 1467,
        "answers": digest(doc),
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "common": shared(curves, targets),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("publication")
    args = parser.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(report(args.publication))
