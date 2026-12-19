"""R1182. Post-hoc upper bounds for arbitrary monotone persistence weights."""

import argparse
import json

import numpy as np
import rtm_link_persistence_score as trial
import torch

study, test = trial.study, trial.test


def solve(h, start, end, y, mass):
    assert h.shape == start.shape == end.shape == y.shape == mass.shape
    assert mass.min() >= 0 and abs(mass.sum() - 1) < 1e-12
    d = end - start
    keys, index = np.unique(h, return_inverse=True)
    a = np.bincount(index, weights=mass * d * d)
    b = np.bincount(index, weights=mass * d * (y - start))
    stack = []
    for i in np.flatnonzero(a > 0):
        stack.append((i, a[i], b[i]))
        while len(stack) > 1:
            j, x, t = stack[-2]
            _, z, u = stack[-1]
            if t / x <= u / z:
                break
            stack[-2:] = [(j, x + z, t + u)]
    coeff = np.zeros(len(a))
    for i, x, t in stack:
        coeff[i] = np.clip(t / x, 0, 1)
    coeff = np.maximum.accumulate(coeff)
    w = coeff[index]
    error = float(np.sum(mass * (start + w * d - y) ** 2))
    g = 2 * (a * coeff - b)
    optimum = min(0.0, float(np.min(np.cumsum(g[::-1]))))
    gap = float(np.sum(g * coeff)) - optimum
    assert -1e-12 <= gap <= 1e-10
    at = np.flatnonzero(np.r_[True, np.diff(coeff) > 0])
    return {
        "error": error,
        "lower": error - max(gap, 0) - 1e-13,
        "gap": gap,
        "levels": len(at),
        "steps": np.column_stack([keys[at], coeff[at]]).tolist(),
    }


def report(model=None, inp=None):
    if inp is None:
        inp = test.data.score.controls()
    y = np.concatenate([inp[k][1].ravel() for k in ("pairs", "mixed")])
    vals = trial.verified(None, trial.LOCK)
    doc = test.b.fresh.read(study.path(None))
    h = np.asarray(doc["persistence"])
    prior = vals["off_prior"]
    path = test.root / (
        "rtm-autoresearch-1181-" + model + ".json"
        if model
        else "rtm-autoresearch-1180-direct.json"
    )
    meta = json.loads(path.read_bytes())
    if model:
        vals.update(trial.verified(model, meta["forecast"]))
        np.testing.assert_array_equal(
            h, test.b.fresh.read(study.path(model))["persistence"]
        )
    ix = np.arange(len(h)) < 8192
    risks = {k: min(meta[k]["brier"].values()) for k in ("pairs", "mixed")}
    cases = {"pairs": ix / 8192, "mixed": (~ix) / 4096}
    cases["balanced"] = (cases["pairs"] + cases["mixed"]) / 2
    risks["balanced"] = min(
        (meta["pairs"]["brier"][k] + meta["mixed"]["brier"][k]) / 2 for k in vals
    )
    output = {}
    for k, p in vals.items():
        if not k.endswith("_full") or (model and k != model + "_full"):
            continue
        rows = {}
        for panel, mass in cases.items():
            modes = {
                "increasing": solve(h, prior, p, y, mass),
                "decreasing": solve(-h, prior, p, y, mass),
            }
            lower = min(v["lower"] for v in modes.values())
            assert (
                lower
                <= min(np.sum(mass * (prior - y) ** 2), np.sum(mass * (p - y) ** 2))
                + 1e-12
            )
            ceiling = risks[panel] - lower
            rows[panel] = {"gainUpper": ceiling, "reference": risks[panel], **modes}
        rows["excluded"] = (
            min(rows[name]["gainUpper"] for name in ("pairs", "mixed")) < 0.0005
        )
        output[k] = rows
    return {
        "run": 1182,
        "newTargets": 0,
        "model": model,
        "direct": trial.LOCK,
        "source": meta["forecast"],
        "readers": output,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    test.b.decoder.print_report(report(parser.parse_args().model))
