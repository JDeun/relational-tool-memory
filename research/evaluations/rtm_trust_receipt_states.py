"""R1523–24. State-dependent convex blends sharing one receipt error per domain."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_receipt_blend as base
import torch

anchor, exact, W = base.anchor, base.exact, base.W
LOCK = "d54261d62b6a4c7b64fa75375d6da78ae6954bcce0ef6eb95d8056fc46cdfbb1"
REF = anchor.post.panel.root / "rtm-autoresearch-1522-blend.json"


def classify(change, recovery):
    against = change <= -np.log(2.0)
    support = change >= np.log(2.0)
    seen = np.logical_or.accumulate(against, axis=-1)
    ordinary = np.where(against, 1, np.where(support, 2, 0))
    if not recovery:
        return ordinary
    return np.where(seen & ~against, np.where(support, 4, 3), ordinary)


def states(mass, actions, recovery):
    """Both potential answers in bit order, before selecting the delivered one."""
    step, side = actions.T
    bit = ((np.arange(4)[None, :] >> side[:, None]) & 1).astype(bool)
    r = np.stack([(mass * sub[:, None, :]).sum(-1) for sub in (~bit, bit)], 1)
    z = np.log(r) - np.log(r[:, ::-1])
    delta = z - np.take_along_axis(z, step[:, None, None], axis=2)
    return classify(
        np.where(np.arange(z.shape[2]) >= step[:, None, None], delta, 0.0), recovery
    )


def select(groups, delivered):
    assert np.isin(delivered, [-1, 0, 1]).all()
    value = groups[np.arange(len(groups)), delivered.clip(0, 1)]
    return np.where(delivered[:, None] < 0, -1, value)


def games(p, y, v, g, count):
    assert g.shape == v.shape[:-1] and g.min() >= 0 and g.max() < count
    return np.stack(
        [
            base.matrices(
                p, y, np.where((g == j)[..., None], v, p[:, :, None, :, None])
            )
            for j in range(count)
        ]
    )


def search(game, steps):
    groups, n, l, k, _ = game.shape
    w = np.full((groups, k), 1 / k)
    prob = np.full((n, l), 1 / l)
    lo, hi = -np.inf, np.inf
    trace = []
    for i in range(steps):
        mv = (game @ w[:, None, None, :, None])[..., 0]
        payoff = (mv * w[:, None, None, :]).sum((0, 3))
        flip = payoff.argmin(1)
        value = float(payoff.min(1).mean())
        grad = (mv * prob[None, :, :, None]).sum(2).mean(1)
        candidate = grad.argmax(1)
        ceiling = float(2 * grad.max(1).sum() - (grad * w).sum())
        if value > lo:
            feasible = w.copy()
            lo = value
        if ceiling < hi:
            witness = (w.copy(), prob.copy())
            hi = ceiling
        assert lo <= hi + 1e-12
        if i in (0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, steps - 1):
            trace.append([i + 1, hi, lo])
        rate = 2 / (i + 3)
        w *= 1 - rate
        w[np.arange(groups), candidate] += rate
        prob *= 1 - rate
        prob[np.arange(n), flip] += rate
    return witness, feasible, trace


def certify(p, y, v, g, witness, feasible):
    n, l, _, h, k = v.shape
    assert np.isin(y, [0, 1]).all()
    contacts, solution, prob = map(
        exact.distribution, (witness[0], feasible, witness[1])
    )
    assert (
        prob.shape == (n, l + 1)
        and contacts.shape == solution.shape
        and contacts.shape[1] == k
    )
    baseline = np.broadcast_to(p[:, :, None, :, None], (*v.shape[:-1], 1))
    vals, d = exact.dyadic(np.concatenate([baseline, v], axis=-1))
    delta = vals[..., 1:] - vals[..., :1]
    residual = y[:, :, None].astype(object) * d - vals[..., 0]
    adverse = prob[:, 1:].astype(object)
    freq = np.stack([W - adverse, adverse], axis=2)[..., None]
    freq = np.broadcast_to(freq, g.shape)
    gain = np.empty(g.shape, dtype=object)
    top = 0
    active = []
    for j in range(len(contacts)):
        ids = g == j
        directions = delta[ids]
        z = directions @ contacts[j].astype(object)
        f = directions @ solution[j].astype(object)
        r = W * residual[ids]
        gain[ids] = f * (2 * r - f)
        mass = freq[ids]
        slope = 2 * W * mass * (r - z)
        linear = slope @ directions
        peak = max(map(int, linear))
        active.append([i for i, x in enumerate(linear) if int(x) == peak])
        top += int((mass * z * z).sum()) + peak
    payoff = gain.sum(-1)
    clean = payoff[:, :, 0].sum(1, keepdims=True)
    scenarios = np.concatenate(
        [clean, clean + payoff[:, :, 1] - payoff[:, :, 0]], axis=1
    )
    den = n * l * h * d * d * W * W
    return {
        "upper": base.fraction(top, den * W),
        "lower": base.fraction(int(scenarios.min(1).sum()), den),
        "contacts": contacts.tolist(),
        "adversary": prob.tolist(),
        "blend": solution.tolist(),
        "active": active,
        "worst": scenarios.argmin(1).tolist(),
    }


def solve(p, y, v, g, count, steps=2048):
    witness, feasible, trace = search(games(p, y, v, g, count), steps)
    proof = certify(p, y, v, g, witness, feasible)
    assert abs(proof["upper"]["gain"] - trace[-1][1]) < 1e-10
    assert abs(proof["lower"]["gain"] - trace[-1][2]) < 1e-10
    return proof | {"trace": trace}


def inputs(raw):
    a, pred, _ = anchor.forecasts(LOCK)
    np.testing.assert_array_equal(a, raw["policies"]["off"])
    p = raw["base"]
    bit = raw["flags"][np.arange(len(a)), a[:, 1]].astype(int)
    pred = {k: anchor.budget.order(p, v, bit) for k, v in pred.items()}
    pred["none"] = np.stack([p, p], 1)
    pred["full"] = anchor.score.err.branches(raw, a)
    keys = sorted(pred)
    stack = np.stack([pred[k] for k in keys], -1)
    g = states(raw["mass"], a, True)
    branches = np.stack([select(g, bit), select(g, 1 - bit)], axis=1)
    plain = np.take([0, 1, 2, 0, 2], branches)
    s = states(raw["mass"], a, False)
    np.testing.assert_array_equal(
        plain, np.stack([select(s, bit), select(s, 1 - bit)], axis=1)
    )
    return keys, stack, plain, branches


def run(raw):
    keys, v, g3, g5 = inputs(raw)
    ref = json.loads(REF.read_bytes())
    assert (
        ref["columns"] == keys
        and ref["source"] == LOCK
        and ref["basis"] == anchor.score.err.LOCK
    )
    results = {}
    for key, sl in anchor.score.err.PANELS.items():
        p, y, values, a, b = [
            x.reshape(16, 16, *x.shape[1:])[sl]
            for x in (raw["base"], raw["labels"], v, g3, g5)
        ]
        single = solve(p, y, values, np.zeros_like(a), 1)
        for field in ("upper", "lower"):
            assert (
                abs(single[field]["gain"] - ref["results"][key][field]["gain"]) < 1e-11
            )
        out = {"single": [single[s]["gain"] for s in ("lower", "upper")]}
        for count, group in ((3, a), (5, b)):
            result = solve(p, y, values, group, count)
            assert result["upper"]["gain"] >= single["lower"]["gain"]
            if count == 5:
                assert result["upper"]["gain"] >= out["3"]["lower"]["gain"]
            out[str(count)] = result
        results[key] = out
    return {
        "runs": [1523, 1524],
        "basis": ref["basis"],
        "source": LOCK,
        "newTargets": 0,
        "columns": keys,
        "steps": 2048,
        "scale": W,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("basis", type=Path)
    torch.set_num_threads(1)
    anchor.post.b.decoder.print_report(
        run(anchor.score.err.inputs(parser.parse_args().basis))
    )
