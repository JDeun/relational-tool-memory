"""R1458. Two orderings of the same records, with the same compatibility prior."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_symmetry as symmetry
import torch

prev, trial, b, digest = symmetry.prev, symmetry.trial, symmetry.b, symmetry.digest
model, query, fit = prev.model, prev.query, prev.fit
PATH = trial.root / "rtm-autoresearch-1458-symmetry.json.gz"
LOCK = "5201a40614ce339f42fd5817a13f623263df86777e0428ae39f9be9ddca34179"


def inputs():
    normal = b.fresh.read(trial.panel.DIRECT)
    reverse = b.fresh.read(symmetry.PATH)
    assert digest(reverse) == LOCK and reverse["input"] == digest(normal) == prev.INPUT
    assert all(
        max(v["maxError"], v["gaps"]["prior_compat"]) <= 1e-9 for v in reverse["rows"]
    )
    assert [r["version"] for r in reverse["rows"]] == [
        r["version"] for r in normal["entries"]
    ]
    return normal["entries"], [r["reverse"] for r in reverse["rows"]]


def features(entries):
    x = np.array([e["x"] for e in entries])
    logs = np.array([e["odds"] for e in entries])
    factor = np.array([e["factors"] for e in entries])
    assert (
        x.shape == (16, 16, 64, 8)
        and logs.shape == x.shape[:-1]
        and factor.shape == logs.shape[:2]
    )
    assert np.all(factor >= 0.5)
    logs = logs + np.log(factor)[..., None]
    x[..., 1] = np.tanh(0.5 * logs)
    p = (1 + x[..., 3] + (1 + x[..., 1]) * x[..., 4]) / 2
    np.testing.assert_allclose(
        p, [e["predictions"]["prior_compat"] for e in entries], atol=1e-12, rtol=0
    )
    return fit.make({"x": x.reshape(-1, 8).tolist(), "odds": logs.ravel().tolist()})


def direction(net, entries, learned):
    x, odds = features(entries)
    cache, prep = query.prepare(net, x)
    pred, times, _, checks = model.predict(net, cache, x, odds, learned)
    hook = prev.forward(
        net,
        cache,
        x,
        odds,
        torch.tensor(learned[model.PRIMARY]["matrix"]),
        pred[model.PRIMARY],
    )
    return {
        "predictions": pred,
        "times": times,
        "reference": prep,
        "hook": hook,
        "checks": checks,
    }


def run(path):
    items = inputs()
    main, _ = prev.weights()
    net = query.write.Query(path)
    assert digest(net.basis.tolist()) == main["basis"]
    before = net.net.ordinary()
    rows = [direction(net, entries, main["learned"]) for entries in items]
    assert torch.equal(before, net.net.ordinary()) and list(before.shape) == [6, 248320]
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    return {
        "run": 1458,
        "parents": [prev.INPUT, LOCK, prev.MAIN],
        "rows": rows,
        "primary": "average_" + model.PRIMARY,
        "ordinary": 0,
        "shape": list(before.shape),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    result = run(args.checkpoint)
    b.fresh.write(PATH, result)
    assert b.fresh.read(PATH) == result
    print(digest(result), [(r["checks"], r["hook"]["error"]) for r in result["rows"]])
