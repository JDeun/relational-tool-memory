"""R2427–2429. Calibrate trust with monotone maps, conditional on the answer."""

import sys

import numpy as np
import rtm_carry_online_current_trust_train as train
import torch

old = train.old
model = train.model
port = train.port
PATH = train.PATH.with_name("rtm-autoresearch-2429-isotonic.npz")


def curve(x, g, d, w):
    """Pool adjacent violators and certify the constrained quadratic optimum."""
    assert x.shape == g.shape == d.shape == w.shape and (d >= 0).all() and (w > 0).all()
    positive = d > 0
    assert positive.any() and (abs(g[~positive]) < 1e-12).all()
    xx, idx = np.unique(x[positive], return_inverse=True)
    idx = idx.ravel()
    wd = np.bincount(idx, weights=(w * d)[positive])
    num = np.bincount(idx, weights=(w * (g + d) / 2)[positive])
    blocks = []
    for i, (a, b) in enumerate(zip(num, wd, strict=True)):
        blocks.append((i, a, b))
        while len(blocks) > 1:
            j, u, v = blocks[-2]
            _, r, s = blocks[-1]
            if u / v <= r / s:
                break
            blocks[-2:] = [(j, u + r, v + s)]
    z = np.empty_like(xx, dtype=float)
    end = len(z)
    for j, u, v in reversed(blocks):
        z[j:end] = np.clip(u / v, 0.0, 1.0)
        end = j
    assert end == 0 and (np.diff(z) >= 0).all()
    # Any feasible vector is a convex mixture of ordered 0/1 step vectors.
    # No first-order descent to any of these vertices proves global optimality.
    grad = 2 * (wd * z - num)
    gap = float(grad @ z - min(0.0, np.cumsum(grad[::-1]).min()))
    assert abs(gap) < 1e-11
    return xx, z, gap


def apply(x, knots, values):
    right = np.searchsorted(knots, x).clip(0, len(knots) - 1)
    left = (right - 1).clip(0)
    return values[np.where(abs(x - knots[left]) <= abs(x - knots[right]), left, right)]


def load(lock):
    assert model.sha(train.PATH) == lock and model.sha(port.WEIGHTS) == port.LOCK
    (x, g, d), dev, c = old.fit.load(port.INPUT)
    with np.load(train.PATH) as f, np.load(port.WEIGHTS) as ref:
        assert str(f["input"]) == port.INPUT and str(f["weights"]) == port.LOCK
        assert tuple(f["names"]) == old.fit.READ and abs(f["checks"]).max() < 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        pred, held = [
            (2 * torch.from_numpy(doc["scores"])).sigmoid().numpy() for doc in (f, ref)
        ]
        assert pred.shape == (6, 128, 9, 4) and held.shape == (6, 384, 9, 4)
        assert np.isfinite(pred).all() and np.isfinite(held).all()
    return (
        pred,
        held,
        x[..., 1, 3].numpy(),
        dev[..., 1, 3].numpy(),
        g.numpy(),
        d.numpy(),
        c,
    )


def prepare(lock):
    pred, held, wrong, test, g, d, constants = load(lock)
    weight = np.broadcast_to(old.W[None, :, None], g.shape)
    stored = {"source": np.array(lock), "names": np.array(old.fit.READ)}
    errors = []
    fitted = []
    gain = []
    for name, x, u in zip(old.fit.READ, pred, held, strict=True):
        y = np.empty_like(x)
        out = np.empty_like(u)
        for k in range(2):
            ix = wrong == k
            xx, z, gap = curve(x[ix], g[ix], d[ix], weight[ix])
            stored[f"{name}_{k}"] = np.stack([xx, z])
            errors.append(gap)
            y[ix] = apply(x[ix], xx, z)
            out[test == k] = apply(u[test == k], xx, z)

        def value(a):
            reward = a * g + a * (1 - a) * d
            cost = d * a * a - a * (g + d)
            np.testing.assert_allclose(reward, -cost, rtol=0, atol=1e-12)
            return float((reward * weight).sum() / (128 * 4))

        constant = constants[1:][wrong.astype(int)]
        v = [value(a) for a in (constant, x, y)]
        assert v[2] + 1e-12 >= max(v[:2])
        print(name, v, flush=True)
        if name == "relationOff":
            np.testing.assert_allclose(y, constant, rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                out, constants[1:][test.astype(int)], rtol=0, atol=1e-12
            )
        gain.append(v)
        fitted.append(out)
    stored.update(
        gaps=np.array(errors), train_gain=np.array(gain), alpha=np.stack(fitted)
    )
    return stored


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
