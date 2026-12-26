"""R1522. Integer witnesses for all static convex blends of fixed predictions."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_receipt_anchor_score as anchor
import rtm_trust_receipt_exact as exact
import torch

W = exact.W


def matrices(p, y, v):
    n, l, _, h, k = v.shape
    assert v.shape == (n, l, 2, h, k) and p.shape == y.shape == (n, l, h)
    d = v - p[:, :, None, :, None]
    # Symmetrization doubles the linear term and contributes one copy of -d².
    r = (y - p)[:, :, None, :, None] - 0.5 * d
    b = r.swapaxes(-1, -2) @ d
    g = (b + b.swapaxes(-1, -2)) / (l * h)
    clean = g[:, :, 0].sum(1, keepdims=True)
    return np.concatenate([clean, clean + (g[:, :, 1] - g[:, :, 0])], axis=1)


def search(game, steps):
    n, l, k, _ = game.shape
    w = np.full(k, 1 / k)
    prob = np.full((n, l), 1 / l)
    upper, lower = np.inf, -np.inf
    trace = []
    for i in range(steps):
        mv = game @ w
        pay = mv @ w
        flips = pay.argmin(1)
        value = pay.min(1).mean()
        grad = (prob[..., None] * mv).sum(1).mean(0)
        candidate = int(grad.argmax())
        ceiling = 2 * grad[candidate] - grad @ w
        if ceiling < upper:
            upper = ceiling
            witness = (w.copy(), prob.copy())
        if value > lower:
            lower = value
            feasible = w.copy()
        assert lower <= upper + 1e-12
        if i in (0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, steps - 1):
            trace.append([i + 1, float(upper), float(lower)])
        rate = 2 / (i + 3)
        w *= 1 - rate
        w[candidate] += rate
        prob *= 1 - rate
        prob[np.arange(n), flips] += rate
    return witness, feasible, trace


def fraction(num, den):
    return {
        "numerator": str(num),
        "denominator": str(den),
        "gain": num / den,
        "below": 2000 * num < den,
    }


def certify(p, y, v, witness, feasible):
    n, l, _, h, k = v.shape
    assert np.isin(y, [0, 1]).all()
    wx, wf = exact.distribution([witness[0], feasible]).tolist()
    prob = exact.distribution(witness[1])
    assert len(wx) == len(wf) == k and prob.shape == (n, l + 1)
    base = np.broadcast_to(p[:, :, None, :, None], (*v.shape[:-1], 1))
    vals, d = exact.dyadic(np.concatenate([base, v], axis=-1))
    delta = vals[..., 1:] - vals[..., :1]
    residual = y[:, :, None].astype(object) * d - vals[..., 0]
    z = delta @ np.array(wx, dtype=object)
    adverse = prob[:, 1:].astype(object)
    mass = np.stack([W - adverse, adverse], axis=2)[..., None]
    constant = int((mass * z * z).sum())
    slope = 2 * W * mass * (W * residual - z)
    linear = np.ravel(slope) @ delta.reshape(-1, k)
    support = [constant + int(t) for t in linear]
    den = n * l * h * d * d * W * W
    upper = fraction(max(support), den * W)
    f = delta @ np.array(wf, dtype=object)
    loss = (f * (2 * W * residual - f)).sum(-1)
    clean = loss[:, :, 0].sum(1, keepdims=True)
    scenarios = np.concatenate([clean, clean + loss[:, :, 1] - loss[:, :, 0]], axis=1)
    lower = fraction(int(scenarios.min(1).sum()), den)
    return {
        "upper": upper,
        "lower": lower,
        "contacts": wx,
        "adversary": prob.tolist(),
        "blend": wf,
        "worst": scenarios.argmin(1).tolist(),
        "active": [i for i, s in enumerate(support) if s == max(support)],
    }


def solve(p, y, v, steps=2048):
    witness, feasible, trace = search(matrices(p, y, v), steps)
    proof = certify(p, y, v, witness, feasible)
    assert abs(proof["upper"]["gain"] - trace[-1][1]) < 1e-10
    assert abs(proof["lower"]["gain"] - trace[-1][2]) < 1e-10
    return proof | {"trace": trace}


def run(raw, lock):
    a, pred, _ = anchor.forecasts(lock)
    np.testing.assert_array_equal(a, raw["policies"]["off"])
    bit = raw["flags"][np.arange(len(a)), a[:, 1]].astype(int)
    p = raw["base"]
    pred = {k: anchor.budget.order(p, v, bit) for k, v in pred.items()}
    pred["none"] = np.stack([p, p], 1)
    pred["full"] = anchor.score.err.branches(raw, a)
    keys = sorted(pred)
    stack = np.stack([pred[k] for k in keys], -1)
    results = {}
    for key, sl in anchor.score.err.PANELS.items():
        values = [
            x.reshape(16, 16, *x.shape[1:])[sl] for x in (p, raw["labels"], stack)
        ]
        results[key] = solve(*values)
    return {
        "run": 1522,
        "basis": anchor.score.err.LOCK,
        "source": lock,
        "newTargets": 0,
        "columns": keys,
        "steps": 2048,
        "scale": W,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    parser.add_argument("--basis", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    anchor.post.b.decoder.print_report(
        run(anchor.score.err.inputs(args.basis), args.lock)
    )
