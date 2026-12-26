"""R784. Accept a learned profile choice only when every delete-group fit agrees."""

import json

import numpy as np
import rtm_internal_selector as selector
import torch

ROOT = selector.ROOT
gate = selector.gate
b = selector.b


def consensus(features, ctx, value, actual, first, baseline, fallback):
    votes = []
    folds = np.arange(len(first)) // 8 % 8
    for group in range(8):
        corrected, off = selector.train(features, ctx, value, actual, skip=group)
        np.testing.assert_array_equal(off, value)
        vote = selector.select(corrected, first)
        np.testing.assert_array_equal(vote[folds == group], baseline[folds == group])
        votes.append(vote)
    stable = (np.asarray(votes) == baseline).all(0)
    choice = np.where(stable, baseline, fallback)
    return choice, {"deferred": int((~stable).sum()), "overrides": int((choice != fallback).sum())}


def main():
    torch.set_num_threads(1)
    prefix = "rtm-autoresearch-783-"
    rows = b.fresh.read(ROOT / (prefix + "inputs.json.gz"))["rows"]
    samples = selector.tasks()
    files = [ROOT / f"{prefix}{k}.json.gz" for k in gate.regime.MODELS]
    reference = json.loads((ROOT / (prefix + "selector.json")).read_bytes())
    old = selector.audit(samples, rows, files)
    assert old["choices"] == reference["choices"] and old["input"] == reference["input"]
    raw = np.array([row[1][:12] for row in rows])
    features = {"linear": raw, "quadratic": gate.quadratic(raw)}
    ctx = np.array([s["ctx"] for s in samples])
    for file in files:
        proof = b.fresh.read(file)
        features[proof["model"]] = np.asarray(proof["aligned"]) - np.asarray(proof["anchors"])[ctx.repeat(3), 16:]
    first = np.array([s["first"] for s in samples])
    value = np.array([s["value"] for s in samples])
    y = np.array([s["label"] for s in samples])
    loss = (np.array([s["forecasts"] for s in samples]) - y[:, None]) ** 2
    actual = (np.array([s["prior"] for s in samples]) - y)[:, None] ** 2 - loss
    novel = np.array([s["novel"] for s in samples])
    decisions = {k: np.array(v) for k, v in old["choices"].items()}
    scores = {k: loss[np.arange(256), v] for k, v in decisions.items()}
    info = {}
    for k, x in features.items():
        choice, info[k] = consensus(x.reshape(256, 3, -1), ctx, value, actual, first, decisions[k], decisions["cause"])
        scores[k + "/stable"] = loss[np.arange(256), choice]
    for name in gate.regime.MODELS:
        result = scores[name + "/stable"]
        controls = ("direct", "cause", "linear/stable", "quadratic/stable", name + "/off")
        comparisons = {k: selector.delayed.compare(scores[k] - result, novel) for k in controls}
        own = selector.delayed.compare(scores[name] - result, novel)
        preserved = old["models"][name]["ordinaryPreserved"]
        passed = preserved and min(own["gain"], own["novel"]) >= 0 and all(v["pass"] for v in comparisons.values())
        info[name].update(comparisons=comparisons, vsOriginal=own, advance=passed)
    b.decoder.print_report(
        {
            "run": 784,
            "newTargets": 0,
            "input": old["input"],
            "decisions": 256,
            "brier": {k: float(v.mean()) for k, v in scores.items()},
            "stability": info,
        }
    )


if __name__ == "__main__":
    main()
