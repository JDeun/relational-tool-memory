"""R2361–2362. Validate the cover by enumeration and exhaust slot-wise grid choices."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_simplex_score as old
import torch

cal, fit, test, bound, simplex = old.cal, old.fit, old.test, old.bound, old.simplex
REF = "5d959316daa5b62b1727cd68c734122d51fe758d48a30de5ae0ba8433f6b3da4"


def cover(b, off, gain, flips):
    tree = simplex.compress(b, off, gain, flips, test.W)
    stack = [("root", np.eye(7))]
    record = {}
    while stack:
        name, v = stack.pop()
        assert len(record) < 5
        ref, edge = simplex.envelope(tree, v)
        z = off + 2 * np.tanh(np.einsum("...k,sk->s...", b, v))
        fire = z.max(0) >= -simplex.EPS
        wait = z.min(0) < simplex.EPS
        costs = [
            bound.tree.solve(-g[..., None], f, a, d, test.W)
            for g, f, a, d in zip(gain, flips, fire, wait, strict=True)
        ]
        upper = -sum(float(c[0]) for c, _ in costs)
        assert abs(ref - upper) < 1e-13
        row = {
            "upper": upper,
            "difference": abs(ref - upper),
            "vertices": v.tolist(),
            "policies": sum(n for _, n in costs),
        }
        if ref >= -1e-13:
            row["split"] = edge
            for i, w in enumerate(simplex.divide(v, edge)):
                assert np.all(w >= 0)
                np.testing.assert_array_equal(w.sum(-1), np.ones(7))
                stack.append((name + str(i), w))
        record[name] = row
    assert len(record) == 5
    return record


def grid(b, off, gain, ref):
    active = np.any(gain != 0, axis=(1, 2))
    b, off, gain = b[active], off[active], gain[active]
    z = off + 2 * np.tanh(np.einsum("...k,sk->s...", b, cal.GRID))
    table = []
    for t in range(3):
        flags = (z[..., t] >= 0).reshape(len(z), -1)
        u, idx, count = np.unique(
            flags, axis=0, return_inverse=True, return_counts=True
        )
        table.append((u, idx.ravel(), count))
    (a, i, ca), (d, j, cd), (e, k, ce) = table
    g = (gain * test.W[None, :, None]).reshape(-1, 4)
    last = np.where(e, g[:, 2], g[:, 3])
    post = np.where(d[:, None, :], g[:, 1], last[None, :, :])
    values = np.stack([np.where(first, g[:, 0], post).sum(-1) for first in a])
    np.testing.assert_allclose(values[i, j, k], ref, atol=1e-13, rtol=0)
    count = ca[:, None, None] * cd[None, :, None] * ce[None, None, :]
    assert count.sum() == len(z) ** 3
    return {
        "distinct": list(values.shape),
        "total": int(count.sum()),
        "nonnegative": int(count[values >= 0].sum()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def report(replay):
    ref = old.read("2360-simplex", REF)
    ctx = test.prepare(replay)
    assert fit.model.sha(old.prior.score.train.PATH) == bound.LOCK
    off = ctx[5]["relationOff"]
    _, held, _, _ = old.prior.score.train.load(bound.INPUT)
    p = fit.masses(torch.from_numpy(ctx[0])).numpy()
    with np.load(old.prior.score.train.PATH) as f:
        b = cal.basis(f["tokens"][0], p, held.numpy())
    loss, base, masks = bound.previous.costs(replay)
    ix = slice(128, 256)
    mask = masks["returnedRule"][1, :, None, :]
    gain = np.moveaxis(((base[ix] - loss[:, ix]) * mask).sum(-1), 0, -1) / mask.sum()
    regions = cover(b[ix], off[ix], gain, ctx[2][ix])
    upper = max(v["upper"] for v in regions.values() if "split" not in v)
    assert abs(upper - ref["continuous"]["upper"]) < 1e-13
    slots = grid(b[ix], off[ix], gain, ref["grid"])
    assert slots["max"] <= regions["root"]["upper"] + 1e-13
    return {"run": 2362, "source": REF, "cover": regions, "slots": slots}


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(test.trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
