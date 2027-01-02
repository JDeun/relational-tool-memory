"""R1220–21. Hindsight envelopes for signed and attenuated causal prefix writes."""

import argparse
import json

import numpy as np
import rtm_trust_surface as surf
import torch

b, root, baseline = surf.b, surf.root, surf.baseline
LOCK = "89cd861197bd449fcb9201206598aa4bae097da1bdba16b87bea0e99774d3c2c"
SPAN = 0.002
MODES = ("B", "C", "D")


def minimum(curve, y, left, right):
    # On each policy interval q is an affine transform of a sigmoid in log-odds.
    n = max(1, int(np.ceil((right - left) / SPAN)))
    grid = np.linspace(left, right, n + 1)
    x = np.asarray(curve)
    assert x.shape == (32, 2, 2) and (x >= 0).all() and (x.sum(2) > 0).all()
    q = surf.predict(x, grid)
    loss = np.square(q - y).sum(1) / 64
    err = 0.5 * (0.125 + np.sqrt(3) / 9) * ((right - left) / n) ** 2 / 8
    lowest = float(loss.min())
    return lowest - err - 1e-12, lowest


def domain(nodes, neutral, y, lo, hi):
    assert -16 <= lo <= 0 <= hi <= 16
    best = np.full((3, 2), np.inf)
    best[1] = minimum(neutral, y, lo, hi)
    for node in nodes:
        curve = node["curve"]
        for a, c in node["ranges"]:
            left, right = max(a, lo), min(c, hi)
            if left > right:
                continue
            fixed = float(np.square(surf.predict(curve, 0.0) - y).sum() / 64)
            best[0] = np.minimum(best[0], (fixed - 1e-12, fixed))
            best[2] = np.minimum(best[2], minimum(curve, y, left, right))
    assert np.isfinite(best).all()
    ref = float(np.square(surf.predict(neutral, 0.0) - y).sum() / 64)
    best = np.minimum(best, ref)
    return ref - best


def aggregate(items):
    x = np.array(items)
    assert x.shape == (128, 3, 2) and np.all(x[:, :, 0] >= x[:, :, 1])
    assert (x[:, :, 0] - x[:, :, 1]).max() < 9e-8
    return {
        name: {
            "upper": float(v[:, 0].mean()),
            "grid": float(v[:, 1].mean()),
            "below": bool(v[:, 0].mean() < 0.0005),
            "positivePaths": int((v[:, 1] > 1e-12).sum()),
        }
        for name, v in zip(
            (*MODES, "any"), (*np.moveaxis(x, 1, 0), x.max(1)), strict=True
        )
    }


def report(model=None, internal=None):
    doc = b.fresh.read(surf.PATH)
    assert surf.digest(doc) == LOCK and doc["source"] == surf.test.prev.LOCK
    old = b.fresh.read(surf.plan.PATH)
    assert surf.digest(old) == doc["source"]
    signal = baseline.link(model, internal if model else surf.DIRECT)
    slot = baseline.trial.data.ORDER.index(("active", 32))
    arms = signal["paths"]["active_32"]
    _, y, _ = surf.plan.age.controls()["pairs"]
    y = y.reshape(128, 64)
    values = {}
    old_loss = []
    for i, (path, original) in enumerate(zip(doc["paths"], old["paths"], strict=True)):
        nodes = path["nodes"]
        assert abs(surf.audit(nodes) - path["overlap"]) < 1e-12
        ref = original["active"]
        (neutral,) = [n["curve"] for n in nodes if n["steps"] == ref["steps"]]
        p = np.asarray(ref["joint"])[:, :, 1].sum(1)
        old_loss.append(((p - y[i]) ** 2).mean())
        gains = []
        target = y[i, 32:]
        for k, v in signal["signals"].items():
            s = v[i][slot] if model else surf.applied(v[i][slot])
            d = arms[i][k]
            surf.verify(nodes, s, d["D"]["steps"], d["D"]["p"])
            z = 16 * s
            gain = domain(nodes, neutral, target, min(0.0, z), max(0.0, z))
            for j, m in enumerate(MODES):
                improvement = float(
                    (
                        (p[32:] - target) ** 2 - (np.asarray(d[m]["p"]) - target) ** 2
                    ).sum()
                    / 64
                )
                assert improvement <= gain[j, 0] + 1e-11
            gains.append(gain)
            values.setdefault(k, []).append(gain)
        values.setdefault("pooled", []).append(np.maximum.reduce(gains))
        if not model:
            for name, t in (("small", 1.6), ("full", 16.0)):
                g = domain(nodes, neutral, target, -t, t)
                values.setdefault(name, []).append(g)
            assert np.all(values["full"][-1][:, 0] + 9e-8 >= values["pooled"][-1][:, 0])
    stats = {k: aggregate(v) for k, v in values.items()}
    if not model:
        prev = json.loads((root / "rtm-autoresearch-1217-direct.json").read_bytes())
        assert (
            prev["source"] == surf.DIRECT
            and abs(np.mean(old_loss) - prev["bestPolicy"]) < 1e-12
        )
        for k, m in zip((*MODES, "any"), (*MODES, "BCD"), strict=True):
            orig = prev["results"]["active_32"]["combined"][m]["independent"]
            assert stats["pooled"][k]["upper"] + 1e-11 >= orig
    return {
        "run": 1221 if model else 1220,
        "source": LOCK,
        "forecasts": internal if model else surf.DIRECT,
        "model": model,
        "newTargets": 0,
        "step": SPAN,
        "base": float(np.mean(old_loss)),
        "bounds": stats,
        "byPath": {k: np.array(v)[:, :, 0].tolist() for k, v in values.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=baseline.trial.internal.MODELS)
    parser.add_argument("--internal")
    args = parser.parse_args()
    assert bool(args.model) == bool(args.internal)
    b.decoder.print_report(report(args.model, args.internal))
