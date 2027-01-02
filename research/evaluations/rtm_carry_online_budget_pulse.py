"""R4225-4229. Learn a common pulse on the first request after each read."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_exposure as base
import torch

dual = base.dual
SLOTS = (3, 0, 2, 1)
original_read = dual.read
old_initial = dual.initial


def output(seed):
    return (
        base.cross.ROOT
        / f"rtm-autoresearch-{4225 + dual.train.SEEDS.index(seed)}-pulse.npz"
    )


def prepare():
    (x, keep, b, c), locks, features = base.prepare()
    tables = np.asarray(
        [f["beta"] for f in json.loads(base.cross.PATH.read_text())["folds"]]
    )
    d, _ = dual.fit.inputs()
    parts = np.zeros((5, 2, 2, 256, 2, 9, 2, 2, 2))
    for i in range(5):
        u, v = d["arrival"][i], d["nextStep"][i]
        time = np.arange(64)
        now = (time == u[:, None]) | ((v > u)[:, None] & (time == v[:, None]))
        with np.load(dual.base.calibration.past.output(i)) as f:
            starts = f["cross"][0]
        for t in range(2):
            a = d["first"][i, t]
            q = d["second"][i, t]
            w = d["weight"][i, t, 0]
            move = starts[t] + 0.8 * (q - starts[t]) - a
            h, p, k = np.where(
                (time >= u[:, None, None]) & (move != 0) & (w[..., None] > 0)
            )
            late = (v[h] > u[h]) & (k >= v[h])
            age = k - np.where(late, v[h], u[h])
            assert np.array_equal(age == 0, now[h, k]) and age.min() >= 0
            delta = move[h, p, k]
            cell = 128 * late + 2 * age + (delta > 0)
            key = 256 * (h // 32) + cell
            rate = tables[i, cell]
            linear = (
                2
                * w[h, p]
                * delta
                * (d["targets"][i, h, k] - a[h, p, k] - rate * delta)
            )
            mass = w[h, p] * delta**2
            share = np.bincount(key, linear)[key] / np.bincount(key, mass)[key]
            left = linear - share * mass
            assert abs(np.bincount(key, left)).max() < 1e-12
            for side, scale in enumerate((rate, 1 - rate)):
                ix = (
                    h,
                    late.astype(int),
                    p,
                    (age > 0).astype(int),
                    (delta < 0).astype(int),
                    side,
                )
                np.add.at(parts[i, t, 0], ix, left * scale)
                np.add.at(parts[i, t, 1], ix, mass * scale**2)

    def split(source, values):
        result = torch.from_numpy(values.reshape(2560, 2, 9, 2, 2, 2))
        assert not result[~keep].any()
        torch.testing.assert_close(result.sum(-3), source, atol=1e-14, rtol=0)
        return result

    linear = split(b, parts[:, :, 0])
    mass = split(c, parts[:, :, 1])
    assert mass.min() >= 0 and not linear[mass == 0].any()
    return (x, keep, linear, mass), locks, features


def initial(kind):
    w = old_initial(kind)
    return torch.cat([w, w.new_zeros(16)]) if kind == "mlp" else w


def read(reader, x, w, kind):
    if kind != "mlp":
        return original_read(reader, x, w, kind)
    h = (x.flatten(1) @ w[:112].reshape(16, 7) + w[112:119]).tanh()
    head = w[119:].reshape(4, 8)
    return h @ head[:, :7].T + head[:, 7]


def loss(reader, items, kind, w, group):
    x, keep, b, c = items
    mask = keep[group]
    rows = x[group][mask].reshape(-1, 2, 8)
    z = read(reader, rows, w, kind)
    pulse = (z[:, 2:3] - z[:, 3:4]) / 2
    s = torch.stack([z[:, :2] + pulse, z[:, :2]], 1).tanh().reshape(-1, 9, 2, 2)
    zero = torch.zeros_like(s)
    f = torch.stack([torch.where(s < 0, s, zero), torch.where(s < 0, zero, s)], -1)
    return (c[group][mask] * f.square() - b[group][mask] * f).sum() / len(group), len(
        rows
    )


def verify(z, x, h):
    assert z["scores"].shape == (6, len(x), 4) and not z["scores"][5].any()
    assert np.isfinite(z["scores"]).all()
    for i, kind in enumerate(("internal", "direct", "mixed", "mlp", "linearized")):
        w = z["w_" + ("internal" if kind == "linearized" else kind)]
        if kind == "mlp":
            assert w.shape == (151,)
            hidden = np.tanh(x @ w[:112].reshape(16, 7) + w[112:119])
            expected = np.stack(
                [hidden @ w[k : k + 7] + w[k + 7] for k in range(119, 151, 8)], 1
            )
        else:
            np.testing.assert_array_equal(w[1, 0], initial(kind)[1, 0])
            a, b = x[:, :8] @ w[0], x[:, 8:] @ w[1]
            if kind == "internal":
                continue
            if kind == "direct":
                prod = a * b
                values = prod[:, ::2] - prod[:, 1::2]
                expected = (values - values.mean(-1, keepdims=True))[:, SLOTS]
            else:
                expected = np.einsum("bi,kij,bj->bk", a, h, b)[:, SLOTS]
        np.testing.assert_allclose(expected, z["scores"][i], atol=1e-10, rtol=0)


def check():
    batch, _, _ = prepare()
    _, keep, b, c = batch
    print("coefficients", b.shape, c.min().item(), keep.sum().item())
    g = torch.arange(32)
    z = initial("mlp").requires_grad_()
    full = loss(None, batch, "mlp", z, g)[0]
    grad = torch.autograd.grad(full, z)[0]
    chunks = [loss(None, batch, "mlp", z, k)[0] for k in g.split(4)]
    average = sum(chunks) / len(chunks)
    torch.testing.assert_close(
        grad, torch.autograd.grad(average, z)[0], atol=1e-14, rtol=0
    )
    assert torch.isfinite(grad).all() and grad[135:].abs().max() > 0
    print("pulse gradient", float(grad[135:].abs().max()))


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(dual, "SLOTS", SLOTS),
        patch.object(dual, "initial", initial),
        patch.object(dual, "prepare", prepare),
        patch.object(dual, "read", read),
        patch.object(dual, "verify", verify),
        patch.object(dual, "loss", loss),
        patch.object(dual, "output", output),
    ):
        if sys.argv[1] == "--check":
            check()
        else:
            dual.run(sys.argv[1])
