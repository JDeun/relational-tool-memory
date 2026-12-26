"""R5580/5581. Compare direction-sensitive features with matched training and transfer controls."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_confirmation_cross_match as base
import torch

match = base.match
REG = "f9c5b118c45e2abd1727f34016f9099eb19c4b60"
MODES = {"combined": (1e-12, True), "safe": (1e-9, True), "unit": (1e-12, False)}
NAMES = (*match.NAMES[:6], "off", "causeOnly", "relationOnly")


def path(name):
    return (
        base.ROOT
        / f"rtm-autoresearch-{base.read.RUN[name] + 4}-confirmation-cross-direction.json"
    )


def normalize(x, limit, keep):
    if x.ndim != 4 or not np.isfinite(x).all() or limit <= 0:
        raise ValueError("Invalid activation")
    r = np.linalg.norm(x, axis=-1, keepdims=True)
    unit = np.divide(x, r, out=np.zeros_like(x), where=r > limit)
    return np.concatenate((x, unit), axis=-1) if keep else unit


def prepare(features, mode):
    if mode not in MODES or len(features) != 10:
        raise ValueError("Missing view")
    updated = []
    for j in (0, 1, 2, 3, 4, 5, 7, 8, 9):
        v = normalize(features[j], *MODES[mode])
        if j in (3, 7, 8, 9):
            assert not v.any()
        updated.append(v)
    if mode == "combined":
        np.testing.assert_array_equal(updated[5], features[6])
    return updated


def study(key, views, train):
    if train not in (0, 1):
        raise ValueError("Unknown training task")
    coeff = []
    for x in views:
        stats = []
        for i in range(4):
            ix = base.select(key, i, train)
            _, _, w = match.balance(key[ix, 2])
            stats.append(match.moments(x[:, :, ix], w))
        coeff.append(np.stack([match.solve(stats, i) for i in range(4)]))
    result = {}
    for g, case in enumerate(base.CASES):
        result[case] = {}
        for t, task in enumerate(base.TASKS):
            a = base.evaluate(key, views, coeff, g, t, neutral=(3, 6, 7, 8))
            result[case][task] = a
    return {
        "beta": [x.tolist() for x in coeff],
        "betaTransfer": [x.mean(0).tolist() for x in coeff],
        **result,
    }


def judge(runs, old):
    results = {}
    for case in base.CASES:
        results[case] = {}
        for t in base.TASKS:
            original = old[case][t]
            first = runs["combined"]["reply"][case][t]
            assert first["rows"] == original["rows"]
            error = float(
                abs(
                    np.array(first["histories"])[:, 5]
                    - np.array(original["histories"])[:, 6]
                ).max()
            )
            assert error < 1e-12
            obs = np.asarray(original["means"])
            values = {
                mode: np.array(x["reply"][case][t]["means"]) for mode, x in runs.items()
            }
            sched = np.asarray(runs["combined"]["schedule"][case][t]["means"])[0]
            controls = np.vstack([obs[1:], *(v[1:] for v in values.values())])

            def better(x, y):
                return bool(x[0] < y[0] and x[1] > y[1])

            threshold = [float(controls[:, 0].min()), float(controls[:, 1].max())]
            tests = {k: better(v[0], threshold) for k, v in values.items()}
            results[case][t] = {
                "error": error,
                "threshold": threshold,
                "beatsControls": tests,
                "beatsOriginal": better(values["combined"][0], obs[0]),
                "scheduleFitLowerLoss": bool(sched[0] < values["combined"][0, 0]),
                "pass": tests["combined"] and tests["safe"],
            }
    return results


def report(name):
    parent = base.path(name)
    ref = json.loads(parent.read_text())
    assert (
        ref["registration"] == base.read.REG
        and ref["calibration"] == base.reference.REG
    )
    assert ref["backbone"] == name and ref["names"] == list(match.NAMES)
    key, idx, views, extra, digests, scale, _ = base.load(name)
    assert ref["digests"] == digests and ref["source"] == base.read.LOCK
    features = base.designs(idx, views, extra, scale)
    runs = {}
    for mode in MODES:
        ready = prepare(features, mode)
        runs[mode] = {task: study(key, ready, t) for t, task in enumerate(base.TASKS)}
        print(mode, flush=True)
    checks = judge(runs, ref["four"])
    return {
        "run": base.read.RUN[name] + 4,
        "registration": REG,
        "parent": base.read.sha(parent),
        "names": NAMES,
        "metrics": ref["metrics"],
        "axes": ref["axes"],
        "backbone": name,
        "settings": MODES,
        "penalty": match.PENALTY,
        "results": runs,
        "comparisons": checks,
        "pass": all(v["pass"] for c in checks.values() for v in c.values()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=base.read.RUN)
    args = p.parse_args()
    torch.set_num_threads(1)
    doc = report(args.name)
    text = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    dest = path(args.name)
    if not dest.exists():
        with dest.open("x") as fp:
            fp.write(text)
    assert text == dest.read_text()
    print(base.read.sha(dest))
    print(doc["pass"])
