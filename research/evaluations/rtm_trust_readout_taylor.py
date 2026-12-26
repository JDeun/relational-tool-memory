"""R1446. Response-free bounds on the necessity of a nonlinear frozen readout."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import rtm_trust_shift_trial as trial
import torch

model, grade, b, digest = trial.model, trial.grade, trial.b, trial.digest
train, adapter = model.train, model.adapter
PATH = trial.root / "rtm-autoresearch-1446-taylor.json"
DEV = trial.root / "rtm-autoresearch-1446-coefficients.json"


def derivatives(net):
    def f(u):
        return net.tail(u.view(1, 8, 2), False).sum()

    zero = torch.zeros(16, dtype=torch.float64)
    g = torch.autograd.functional.jacobian(f, zero)
    h = torch.autograd.functional.hessian(f, zero)
    err = float((h - h.T).abs().max())
    match = float((g - net.grad[False].flatten()).abs().max())
    assert err < 1e-10 and match < 1e-10
    check = []
    rng = torch.Generator().manual_seed(144601)
    for _ in range(4):
        v = torch.randn(16, dtype=torch.float64, generator=rng)
        v = v / v.norm()
        step = 0.0001
        a, c = f(step * v), f(-step * v)
        e1 = float(abs((a - c) / (2 * step) - g @ v))
        e2 = float(abs((a + c - 2 * f(zero)) / step**2 - v @ h @ v))
        check.append([e1, e2])
    assert max(p[0] for p in check) < 1e-6 and max(p[1] for p in check) < 1e-4
    return g, h, {"symmetry": err, "gradient": match, "central": check}


def bound(p, c):
    a = grade.ceiling(p, c)
    b = grade.ceiling(c, p)
    diff = abs(p - c)
    np.testing.assert_allclose(a + b, 2 * diff, atol=1e-14, rtol=0)
    return {
        "forward": float(a.mean()),
        "reverse": float(b.mean()),
        "meanAbs": float(diff.mean()),
        "maxAbs": float(diff.max()),
        "below": bool(max(a.mean(), b.mean()) < grade.LIMIT),
    }


@torch.no_grad()
def benchmark(net, x, w, g, h):
    def read(z, k):
        u = adapter.write(z, w)
        if k == "full":
            s = net.score(u)
        else:
            d = adapter.coefficients(u.double(), net.mass).flatten(1)
            s = d @ g
            if k == "second":
                s = s + 0.5 * ((d @ h) * d).sum(-1)
            s = s / net.scale[False]
        return train.adjust(z, s)

    order = ("first", "second", "full")
    for k in order:
        read(x[:128], k)
    times = {k: [] for k in order}
    out = {}
    for i in range(3):
        for k in order[i:] + order[:i]:
            start = perf_counter()
            result = torch.cat([read(z, k) for z in x.split(128)])
            times[k].append(perf_counter() - start)
            arr = result.numpy()
            assert arr.shape == (16384,) and arr.min() >= 0 and arr.max() <= 1
            if k in out:
                np.testing.assert_allclose(out[k], arr, atol=1e-12, rtol=0)
            out[k] = arr
    ratios = {k: median(times["full"]) / median(v) for k, v in times.items()}
    return out, {
        "seconds": times,
        "speedup": ratios,
        "digest": {k: digest(v.tolist()) for k, v in out.items()},
    }


def report(path, held):
    cfg, weights = model.weights()
    start = perf_counter()
    net = train.load(path)
    load = perf_counter() - start
    assert cfg == train.describe(net)
    start = perf_counter()
    g, h, checks = derivatives(net)
    prep = perf_counter() - start
    basis = {"g": g.tolist(), "h": h.tolist(), "checks": checks}
    if held:
        dev = json.loads(DEV.read_text())
        assert dev["basis"] == basis and dev["training"] == model.LOCK
        seal = json.loads(trial.SEAL.read_text())
        doc, pred = map(b.fresh.read, (trial.panel.INPUT, model.PATH))
        assert digest(doc) == seal["inputs"] and digest(pred) == seal["predictions"]
        arms = trial.confirm(doc, pred)
        x = model.features(doc)[-1]
        source = digest(seal)
        regions = {"usual": slice(0, 8192), "shifted": slice(8192, None)}
    else:
        x, _ = train.fit.make(train.fit.inputs()["train"])
        source = train.fit.LOCK
        regions = {"development": slice(None)}
    out, bench = benchmark(net, x, weights[model.PRIMARY], g, h)
    if held:
        np.testing.assert_allclose(
            out["full"], arms[model.PRIMARY].ravel(), atol=1e-10, rtol=0
        )
    results = {
        k: {m: bound(out["full"][s], out[m][s]) for m in ("first", "second")}
        for k, s in regions.items()
    }
    return {
        "run": 1446,
        "targets": 0,
        "held": held,
        "training": model.LOCK,
        "source": source,
        "basis": basis,
        "loadSeconds": load,
        "derivativeSeconds": prep,
        "timing": bench,
        "regions": results,
        "below": all(v["second"]["below"] for v in results.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--held", action="store_true")
    args = p.parse_args()
    dest = PATH if args.held else DEV
    assert not dest.exists()
    doc = report(args.checkpoint, args.held)
    with dest.open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    print(doc["regions"], doc["timing"]["speedup"], doc["basis"]["checks"])
