"""R1855. Replay a margin-based choice and the frozen one-inspection controls."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_trust_analog_allocate_bound as source
import rtm_trust_analog_benefit as fit
import torch

prior = fit.prior
PRIMARY = "internal_ridge"
ARMS = fit.fit.tilt.ARMS
original = prior.risks


def apply(cases, params, hit):
    mean, sd, w = params
    results = []
    for d, (x, h, r) in enumerate(cases):
        predicted = (x - mean) / sd @ w[1:] + w[0]
        assert np.isfinite(predicted).all()
        current = predicted <= 0
        history = np.where(hit, h[1], h[0])
        results.append((np.where(current, r[d], history), current))
    return tuple(np.stack(v) for v in zip(*results, strict=True))


def validate(f):
    assert str(f["source"]) == fit.run.LOCK and tuple(f["names"]) == ARMS
    assert f["checks"].max() < 1e-8
    np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
    rows, y = fit.mem.inputs()
    train = rows["train"]
    ctx = fit.fit.context(train)
    with np.load(fit.mem.PATH, allow_pickle=False) as bank:
        _, p, pick, hit = fit.run.inputs(
            train, train, y, bank["trainIndex"], bank["trainDistance"]
        )
    np.testing.assert_array_equal(pick, f["pick"])
    np.testing.assert_array_equal(p, f["prob"])
    params = list(zip(f["mean"], f["sd"], f["weights"], strict=True))
    for v, coef in zip(f["scores"], params, strict=True):
        for a, b in zip(fit.train(ctx, v, p, hit, y), coef, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    return params


def report(lock):
    sha = fit.mem.data.seal.sha
    path = fit.mem.data.root / "rtm-autoresearch-1852-allocation.json"
    assert sha(path) == source.REF and sha(fit.PATH) == lock
    assert (
        sha(fit.fit.PATH) == fit.run.LOCK
        and sha(fit.mem.PATH) == fit.run.learn.exp.LOCK
    )
    ref = json.loads(path.read_text())["panels"]
    with np.load(fit.PATH, allow_pickle=False) as f:
        params = validate(f)
    times = dict.fromkeys(ARMS, 0.0)

    def risks(ctx, scores, prob, hit, y, e):
        values, rates = original(ctx, scores, prob, hit, y, e)
        for arm, s, coef in zip(ARMS, scores, params, strict=True):
            start = perf_counter()
            mass = fit.fit.calibrated(ctx, torch.from_numpy(s)).numpy()
            cases = fit.cases(mass, prob, e)
            pred, use = apply(cases, coef, hit)
            times[arm] += perf_counter() - start
            before = prior.policy(mass, prob, hit, e)
            np.testing.assert_allclose(
                pred,
                np.where(use, before["current"], before["history"]),
                atol=1e-12,
                rtol=0,
            )
            np.testing.assert_array_equal(use, apply(cases, coef, ~hit)[1])
            loss = (pred - y.ravel()) ** 2
            values[arm + "_ridge"] = (1 - e) * loss[0] + e * loss[1]
            rates[arm + "_ridge"] = (1 - e) * use[0] + e * use[1]
        return values, rates

    with patch.multiple(prior, risks=risks, PRIMARY=PRIMARY):
        doc = prior.report(source.LOCK)
    for tag, panels in doc["panels"].items():
        for name, group in panels.items():
            for e, row in group.items():
                for label in ("matched", "mismatch"):
                    old = ref[tag][name][e][label]
                    assert len(row[label]) == len(old) + 6
                    for k, v in old.items():
                        assert abs(row[label][k]["brier"] - v["brier"]) < 1e-12
                        assert row[label][k]["byStage"] == v["byStage"]
    return doc | {"run": 1855, "training": lock, "previous": source.REF}, times


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc, times = report(sys.argv[1])
    if len(sys.argv) > 2:
        with Path(sys.argv[2]).open("x") as f:
            print(
                json.dumps(
                    {"run": 1855, "source": sys.argv[1], "seconds": times},
                    sort_keys=True,
                ),
                file=f,
            )
    print(json.dumps(doc, sort_keys=True, allow_nan=False))
