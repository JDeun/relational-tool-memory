"""R2053. Oracle timing ceilings for choosing between frozen readouts and keep."""

import json
import sys

import numpy as np
import rtm_carry_transfer_envelope as bound
import torch

trial = bound.trial


def solve(a, b, c, d, e):
    # Maximize 2*d*x + 2*e*y - a*x^2 - 2*b*x*y - c*y^2,
    # subject to nonnegative x,y and x+y<=1. A singular optimum touches an edge.
    def unit(p, q):
        return np.divide(p, q, out=np.zeros_like(p), where=q > 0).clip(0, 1)

    z = np.zeros_like(d)
    u = unit(d - e + c - b, a - 2 * b + c)
    det = a * c - b * b
    x = unit(c * d - b * e, det)
    y = unit(a * e - b * d, det)
    valid = (det > 0) & (x + y <= 1)
    pairs = (
        (z, z),
        (unit(d, a), z),
        (z, unit(e, c)),
        (u, 1 - u),
        (np.where(valid, x, 0), np.where(valid, y, 0)),
    )
    vx, vy = map(np.stack, zip(*pairs, strict=True))
    f = 2 * (vx * d + vy * e) - a * vx**2 - 2 * b * vx * vy - c * vy**2
    j = f.argmax(0)
    i = np.arange(len(a))
    x, y = vx[j, i], vy[j, i]
    dx, dy = 2 * (d - a * x - b * y), 2 * (e - c * y - b * x)
    # A tangent to a concave objective majorizes every feasible improvement.
    gap = np.maximum(np.maximum(dx, dy), 0) - dx * x - dy * y
    assert (x >= 0).all() and (y >= 0).all() and (x + y <= 1 + 1e-14).all()
    assert np.max(gap, initial=0) < 1e-10
    return x, y, f[j, i], gap


def grouped(p, y, key):
    assert p.shape == (3, *key.shape) and np.isin(y, [0, 1]).all()
    _, index = np.unique(key.ravel(), return_inverse=True)
    a, b = p[1:] - p[0]
    r = y - p[0]
    params = [
        np.bincount(index, v.ravel()) for v in (a * a, a * b, b * b, a * r, b * r)
    ]
    x, z, maximum, gap = solve(*params)
    delta = a * x[index].reshape(key.shape) + b * z[index].reshape(key.shape)
    benefit = r * r - (r - delta) ** 2
    np.testing.assert_allclose(
        np.bincount(index, benefit.ravel()), maximum, atol=1e-12, rtol=0
    )
    return benefit, float(np.max(gap, initial=0))


def clocks(slot, steps):
    h, p, t = slot.shape
    count = (steps[:, :, None] <= np.arange(t)).sum(1)
    assert (slot <= count[:, None]).all()
    path = np.arange(h * p).reshape(h, p, 1)
    record = 9 * path + slot
    return record, 9 * record + count[:, None], t * path + np.arange(t)


def ceiling(p, y, slot, steps):
    assert p.shape == (3, *slot.shape)
    assert np.allclose(p[:, slot == 0], p[0, slot == 0], atol=1e-12, rtol=0)
    rows = {}
    prior = None
    for name, key in zip(
        ("record", "confirmation", "request"), clocks(slot, steps), strict=True
    ):
        gain, gap = grouped(p, y, key)
        per_path = gain.sum(-1)
        assert per_path.min() >= -1e-11
        if prior is not None:
            assert (per_path >= prior - 1e-10).all()
        prior = per_path
        vals = np.einsum("hp,p->h", per_path, trial.reuse.W) / 64
        rows[name] = {"panels": vals.reshape(3, 128).mean(1).tolist(), "maxGap": gap}
    naive = ((p[0] - y) ** 2 - (p - y) ** 2).max(0)
    np.testing.assert_allclose(gain, naive, atol=1e-12, rtol=0)
    return rows


def report(lock):
    a, b = bound.data(lock)
    y, _ = trial.trial.trial.evidence()
    src = trial.reuse.source
    assert (
        trial.trial.sha(src.data.run.PATH)
        == "8951d4b60c36c5e4ef4f82603c9c31fcc28db1bf92cb0b8c9e27e5e9477f3302"
    )
    with np.load(src.data.run.PATH) as base, np.load(src.PATH) as doc:
        steps = base["steps"]
        slot = doc["test_slot"]
    rows = {
        k: ceiling(p, y, slot, steps) for k, p in (("internal", a), ("distilled", b))
    }
    r = rows["internal"]
    fixed = np.array(r["record"]["panels"])
    per_request = np.array(r["request"]["panels"])
    return {
        "run": 2053,
        "source": lock,
        "development": True,
        "newTargets": 0,
        "oracle": True,
        "rows": rows,
        "predictionMet": bool(np.all(per_request > fixed) and fixed.min() < 0.0005),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
