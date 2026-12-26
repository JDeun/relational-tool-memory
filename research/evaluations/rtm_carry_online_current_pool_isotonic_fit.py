"""R2681–2685. Cross-fit monotone response to estimated ongoing change or fault."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current as current
import rtm_carry_online_current_pool_conflict as gate
import torch

cal = gate.cal.fit
prev = cal.prev
train = prev.train
PATH = cal.PATH.with_name("rtm-autoresearch-2685-isotonic.json")


def bins(p):
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    return np.minimum((p * 8).astype(int), 7)


def activity(steps, flips, held):
    tag = "test_" if held else ""
    timeline = current.inputs.train.trace.timeline
    assert current.model.sha(current.inputs.PATH) == current.LOCK
    assert (
        current.model.sha(timeline.PATH) == current.inputs.train.trace.trial.prior.LOCK
    )
    with np.load(timeline.PATH) as data:
        np.testing.assert_array_equal(steps, data[tag + "steps"])
        np.testing.assert_array_equal(flips, data[tag + "flips"])
    with np.load(current.inputs.PATH) as data:
        x = data[tag + "x"]
    p = x[..., 1, 3:5].sum(-1)
    n, err = gate.score.trial.prefix.audit(np.stack([p, bins(p)], -1), steps, flips)
    assert n > 0 and err < 1e-10
    return p, {"prefixes": n, "error": err}


def isotonic(num, den):
    assert num.shape == den.shape == (8,) and np.isfinite([num, den]).all()
    assert den.min() >= 0 and not num[den == 0].any()
    blocks = []
    for j in np.flatnonzero(den > 0):
        blocks.append((j, num[j], den[j]))
        while len(blocks) > 1:
            a, u, v = blocks[-2]
            _, s, t = blocks[-1]
            if u / v <= s / t:
                break
            blocks[-2:] = [(a, u + s, v + t)]
    out = np.zeros(8)
    for a, u, v in blocks:
        out[a:] = np.clip(u / v, 0, 1)
    return out


def objective(num, den, rates):
    return float(np.sum(rates * (den * rates - 2 * num)))


def enumerate_min(num, den):
    # Exhaustively consider every contiguous pooling of positive-mass bins.
    keep = den > 0
    n = int(keep.sum())
    if n == 0:
        return 0.0
    loss = np.inf
    for code in range(1 << (n - 1)):
        cuts = [j + 1 for j in range(n - 1) if code & (1 << j)]
        starts = np.array([0, *cuts])
        sizes = np.diff([*starts, n])
        means = np.add.reduceat(num[keep], starts) / np.add.reduceat(den[keep], starts)
        rates = np.clip(means, 0, 1)
        if (np.diff(rates) >= 0).all():
            loss = min(loss, objective(num[keep], den[keep], np.repeat(rates, sizes)))
    return loss


def solve(idx, w, h, r):
    def sums(x):
        return np.bincount(idx, weights=w * x, minlength=8)

    num = sums(h * r)
    den = sums(h * h)
    rate = isotonic(num, den)
    pooled = cal.coefficient(np.column_stack([num, den]))
    loss = objective(num, den, rate)
    error = abs(loss - enumerate_min(num, den))
    assert error < 1e-12 and loss <= min(0.0, objective(num, den, pooled)) + 1e-12
    np.testing.assert_allclose(
        loss,
        np.dot(w, (h * rate[idx]) ** 2 - 2 * h * rate[idx] * r),
        atol=1e-12,
        rtol=0,
    )
    return {
        "num": num.tolist(),
        "den": den.tolist(),
        "rate": rate.tolist(),
        "pooled": pooled,
        "objective": loss,
        "error": error,
    }


def fit(batch, lock):
    assert lock == cal.HEADS
    heads, source = prev.load(lock)
    x, values, d, resid = prev.base.prepare(batch)
    f = batch[0] + d
    q = prev.branches(source, False)
    np.testing.assert_allclose(q[..., 2], f, atol=1e-11, rtol=0)
    delta = q[..., :2] - f[..., None]
    weight = np.broadcast_to(train.W[None, :, None, None] / 4, d.shape)
    with np.load(train.data.rank.PATH) as doc:
        assert train.model.sha(train.data.rank.PATH) == train.data.score.TRAIN
        steps = doc["steps"]
        np.testing.assert_array_equal(batch[3][:, 0], steps[:, :4])
        p, audit = activity(steps, doc["flips"], False)
    mask = gate.conflict(batch[0], q[..., 0], f)
    assert not (mask & (np.arange(64) < batch[3][..., None] + 2)).any()
    idx = np.broadcast_to(bins(p)[:, :, None], mask.shape)[mask]
    w = weight[mask]
    rows = {}
    for k in prev.NAMES:
        h, check = cal.crossfit(
            x, values, k, delta, resid, weight, cal.partition(), heads[k]
        )
        rows[k] = {**solve(idx, w, h[mask], resid[mask]), "headError": check}
    return {
        "run": 2685,
        "heads": lock,
        "activity": current.LOCK,
        "seed": cal.SEED,
        "audit": audit,
        "mass": np.bincount(idx, weights=w, minlength=8).tolist(),
        "rows": rows,
    }


def load(lock):
    assert train.model.sha(PATH) == lock
    doc = json.loads(PATH.read_text())
    assert (
        doc["run"] == 2685
        and doc["heads"] == cal.HEADS
        and doc["activity"] == current.LOCK
    )
    assert doc["seed"] == cal.SEED and set(doc["rows"]) == set(prev.NAMES)
    rates = {}
    for k, r in doc["rows"].items():
        num, den = np.array(r["num"]), np.array(r["den"])
        rates[k] = isotonic(num, den)
        np.testing.assert_array_equal(rates[k], r["rate"])
        assert r["pooled"] == cal.coefficient(np.column_stack([num, den]))
    return rates, doc["rows"]["internal"]["pooled"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = fit(train.paths(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
