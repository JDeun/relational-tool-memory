"""R1507–1508. Bounds with separate monotone curves for observable contexts."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import rtm_trust_receipt_exact as e
import torch

m = e.m


def contexts(age, delta, answer):
    delay = np.searchsorted([4, 16], age, side="right")
    size = np.searchsorted([0.025, 0.1, 0.25], np.abs(delta), side="right")
    sign = (delta >= 0).astype(int)
    delay, size, answer, sign = np.broadcast_arrays(delay, size, answer, sign)
    return {
        "delay": delay,
        "size": size,
        "answer": answer,
        "sign": sign,
        "joint": ((delay * 4 + size) * 2 + answer) * 2 + sign,
    }


def groups(raw, k, sl, p, q):
    ids = np.arange(256).reshape(16, 16)[sl]
    action = raw["policies"][k][ids]
    age = np.arange(q.shape[-1]) - action[:, :, 0, None, None]
    bit = raw["flags"][ids, action[:, :, 1]].astype(int)
    delivered = np.stack((bit, 1 - bit), 2)[..., None]
    return contexts(age, q - p[:, :, None], delivered)


def rank(ix, group):
    width = int(ix.max() + 1)
    labels, idx = np.unique(group.ravel() * width + ix, return_inverse=True)
    edges = np.flatnonzero(np.diff(labels // width)) + 1
    cuts = np.r_[0, edges, len(labels)]
    return idx.ravel(), [slice(int(a), int(b)) for a, b in itertools.pairwise(cuts)]


def response(w, idx, parts, b, c):
    n, l, _, h = b.shape
    alt = w[:, 1:]
    assert w.min() >= 0 and np.max(np.abs(w.sum(1) - 1)) < 1e-12
    freq = np.stack((1 - alt, alt), 2)[..., None] / (n * l * h)
    u, v = [np.bincount(idx, weights=(a * freq).ravel()) for a in (b, c)]
    t = np.empty_like(u)
    bound = 0.0
    for part in parts:
        t[part] = m.isotonic(u[part], v[part])
        bound += m.ceiling(u[part], v[part], t[part])
    value = float((t * (u - v * t)).sum())
    assert -1e-12 <= bound - value < 1e-10
    return t[idx].reshape(b.shape), bound, value


def solve(data, group, steps=128):
    _r, p, q, y = data
    ix, b, c = m.terms(*data)
    idx, parts = rank(ix, group)
    n, l, _, _ = b.shape
    w = np.full((n, l + 1), 1 / (l + 1))
    best, top, avg = 0.0, float("inf"), 0.0
    trace = []
    for i in range(steps):
        f, bound, val = response(w, idx, parts, b, c)
        lower, flip, scenarios = m.worst(f * (b - f * c))
        assert abs((w * scenarios).sum(1).mean() - val) < 1e-12
        avg = avg + (f - avg) / (i + 1)
        smooth = m.worst(avg * (b - avg * c))[0]
        best = max(best, lower, smooth)
        if bound < top:
            top = bound
            witness = w.copy()
        assert best <= top + 1e-12
        if i in (0, 1, 3, 7, 15, 31, 63, steps - 1):
            trace.append([i + 1, top, best, bound, lower, smooth])
        eta = 2 / (i + 3)
        w *= 1 - eta
        w[np.arange(n), flip] += eta
    weights = e.distribution(witness)
    z = np.rint(response(weights / e.W, idx, parts, b, c)[0] * e.A).astype(np.int64)
    const, grad, den = e.tangent(p, q, y, weights, z)
    total = sum(map(int, const.flat))
    for value in np.unique(group):
        select = group == value
        g = np.zeros(int(idx.max() + 1), dtype=object)
        np.add.at(g, idx[select.ravel()], grad[select])
        total += max(0, max(np.cumsum(g[::-1])))
    assert abs(total / den - top) < 1e-10
    return {
        "upper": total / den,
        "numerator": str(total),
        "denominator": str(den),
        "below": 2000 * total < den,
        "feasible": best,
        "curves": len(parts),
        "trace": trace,
        "weights": weights.tolist(),
        "contacts": m.err.trial.digest(z.tolist()),
    }


def evaluate(raw):
    results = {}
    for k in ("horizon", "off"):
        results[k] = {}
        for name, sl in m.err.PANELS.items():
            data = m.cases(raw, k, sl)
            partitions = groups(raw, k, sl, data[1], data[2])
            results[k][name] = {
                label: solve(data, g) for label, g in partitions.items()
            }
    return {
        "runs": [1507, 1508],
        "basis": m.err.LOCK,
        "newTargets": 0,
        "steps": 128,
        "policies": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("basis", type=Path)
    torch.set_num_threads(1)
    m.err.trial.b.decoder.print_report(
        evaluate(m.err.inputs(parser.parse_args().basis))
    )
