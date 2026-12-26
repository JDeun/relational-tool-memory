"""R1146. Lower-bound Brier loss at every common event prevalence, fixed scores."""

import argparse
import json
from heapq import heappop, heappush

import numpy as np
import rtm_age_transport_score as trial
import torch

test = trial.test


def endpoints(x, s, high):
    # t=0 and t=1 for the chance of onset within the entire horizon.
    a, b = np.moveaxis(2 * np.asarray(x).reshape(-1, 2, 4, 2), 1, 0)
    f = a[:, 1:].sum((1, 2))
    assert 0 < high < 1 and np.all(f <= high + 1e-12)
    no = b[:, 0] / (1 - f[:, None])
    yes = b[:, 1:].sum(1) * np.exp(16 * np.asarray(s)[:, None])
    one = no * np.maximum(0.0, 1 - f[:, None] / high) + yes / high
    d0, d1 = no.sum(1), one.sum(1)
    assert min(d0.min(), d1.min()) > 0
    return d0, d1, no[:, 1] / d0, one[:, 1] / d1


def value(params, t):
    a, b, x, y = params
    return ((1 - t) * a * x + t * b * y) / ((1 - t) * a + t * b)


def solve(params, y, tol=5e-9):
    a, b, x, z = params
    assert all(v.shape == y.shape and np.isfinite(v).all() for v in params)
    assert np.all((y >= 0) & (y <= 1)) and min(a.min(), b.min()) > 0
    num = a * b * abs(z - x)
    slope = abs(b - a)
    seen = {}
    pending = []

    def get(t):
        p = value(params, t)
        if t not in seen:
            seen[t] = float(((p - y) ** 2).mean())
        return p

    def add(l, r):
        left, right = get(l), get(r)
        free = float(
            (
                (np.clip(y, np.minimum(left, right), np.maximum(left, right)) - y) ** 2
            ).mean()
        )
        denom = np.minimum((1 - l) * a + l * b, (1 - r) * a + r * b)
        deriv = num / denom**2
        bound = float((deriv * (2 * deriv + 4 * slope / denom)).mean())
        lower = max(free, min(seen[l], seen[r]) - bound * (r - l) ** 2 / 8)
        assert lower <= min(seen[l], seen[r]) + 1e-12
        heappush(pending, (lower - 1e-12, l, r))

    add(0.0, 1.0)
    while (gap := min(seen.values()) - pending[0][0]) > tol:
        _, l, r = heappop(pending)
        mid = (l + r) / 2
        assert l < mid < r and len(seen) < 50000
        add(l, mid)
        add(mid, r)
    t = min(seen, key=seen.get)
    assert 0 <= gap <= tol
    return {
        "bestRate": t,
        "observed": seen[t],
        "lower": pending[0][0],
        "gap": gap,
        "steps": len(seen),
    }


def report(model):
    prior = json.loads((test.root / f"rtm-autoresearch-1145-{model}.json").read_bytes())
    held = test.b.fresh.read(test.data.PATH)
    assert test.digest(held) == test.direct.SOURCE
    x = held["held"]["x"]
    ref = test.b.fresh.read(test.direct.PATH)
    assert test.digest(ref) == test.prior.trial.FROZEN
    freq = test.b.fresh.read(test.data.freq.PATH)
    assert test.digest(freq) == prior[model]["validation"]["prevalence"]
    proof, meta = test.prior.load_model(model)
    assert meta["sha256"] == prior[model]["validation"]["sha256"]
    sources = {k: np.asarray(v["s"]) for k, v in ref["outputs"].items()}
    sources.update({"off": np.zeros(12288), model: proof["residual"]})
    inputs = test.data.score.controls()
    out = {}
    for k, idx in (("pairs", slice(None, 8192)), ("mixed", slice(8192, None))):
        losses = prior["direct"][k]["brier"]
        best = min(losses, key=losses.get)
        y = inputs[k][1].ravel()
        rows = {}
        for name, s in sources.items():
            params = tuple(w[idx] for w in endpoints(x, s, freq["high"]))
            key = (
                "age_both"
                if name == "off"
                else model + "_original"
                if name == model
                else name
            )
            low = "low_learned" if name == "off" else name + "_transfer"
            for rate, label in ((freq["high"], key), (freq["low"], low)):
                actual = float(((value(params, rate) - y) ** 2).mean())
                assert abs(actual - prior[model][k]["brier"][label]) < 1e-12
            row = solve(params, y)
            gain = losses[best] - row["lower"]
            rows[name] = row | {"gainUpper": gain, "below": gain < 0.0005}
        out[k] = {"control": best, "reference": losses[best], "curves": rows}
    return {
        "run": 1146,
        "model": model,
        "heldTargets": 12288,
        "newTargets": 0,
        "source": meta["sha256"],
        "reference": test.digest(prior),
        **out,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS, required=True)
    test.b.decoder.print_report(report(parser.parse_args().model))
