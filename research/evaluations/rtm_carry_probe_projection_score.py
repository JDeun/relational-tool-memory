"""R1871. Paired comparisons for causal readouts projected onto a memory decision."""

import json
import sys

import numpy as np
import rtm_carry_probe_projection as study
import torch

prev = study.study.prev


def load(lock):
    assert prev.b.decoder.sha256_file(study.PATH) == lock
    with np.load(study.PATH, allow_pickle=False) as f:
        source = str(f["source"])
        doc = study.prepare(source)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
        return (
            dict(zip(doc["names"].tolist(), doc["p"], strict=True)),
            doc["lag"],
            source,
        )


def assess(model, forecasts, y, groups, draws):
    cand = forecasts[model + "_cause"]
    loss = (cand - y) ** 2
    later = groups["later"]
    protected = ("change", "fault", "ruleReturn", "faultReturn", "novel")
    compare = ("keep", "linear_cause", "bilinear_cause")
    margins = {}
    paired = {}
    labels = [
        *study.study.trial.NAMES,
        model + "_both",
        model + "_outcome",
        model + "_raw",
        model + "_reverse",
        model + "_nearest",
    ]
    labels += [
        name + "_" + k
        for name in ("linear", "bilinear")
        for k in (*study.transfer.modes, "raw")
    ]
    assert len(set(labels)) == len(labels) == 19
    counts = later.sum((1, 2))
    for name in labels:
        delta = (forecasts[name] - y) ** 2 - loss
        margins[name] = (np.where(later, delta, 0).sum((1, 2)) / counts).tolist()
        if name in compare:
            paired[name] = {
                k: prev.paired.estimate(delta, draws, sel) for k, sel in groups.items()
            }
    p, q = forecasts["keep"], forecasts["mask"]
    differs = later & (p != q)
    keep = int(((cand == p) & differs).sum())
    mask = int(((cand == q) & differs).sum())
    passed = (
        min(min(v) for v in margins.values()) >= 0.0005
        and all(paired[k]["later"]["bounds"][0] > 0 for k in compare)
        and all(paired["keep"][k]["mean"] >= 0 for k in protected)
    )
    return {
        "pass": bool(passed),
        "margins": margins,
        "paired": paired,
        "keep": keep,
        "mask": mask,
        "partial": int(differs.sum()) - keep - mask,
        "identical": int((later & ~differs).sum()),
        "brier": float(loss[later].mean()),
    }


def report(lock):
    forecasts, lag, source = load(lock)
    _, _, matched, y, phase, novel = prev.direct.load()
    later = lag > 0
    assert later.sum() == 15746
    groups = {
        "later": later,
        "novel": later & novel[..., None],
        "unmatched": later & ~matched[..., None],
    }
    for i, k in enumerate(("change", "fault", "ruleReturn", "faultReturn"), 1):
        groups[k] = later & matched[..., None] & (phase == i)
    draws = prev.paired.draws()
    rows = {m: assess(m, forecasts, y, groups, draws) for m in study.transfer.models}
    checks = [rows[k]["paired"]["keep"] for k in ("olmo-1b", "qwen-2b")]
    return {
        "run": 1871,
        "development": True,
        "source": lock,
        "internal": source,
        "newTargets": 0,
        "models": rows,
        "predictionMet": bool(
            all(r["later"]["mean"] > 0 for r in checks)
            and any(r["ruleReturn"]["mean"] > 0 for r in checks)
        ),
        "pass": all(v["pass"] for v in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
