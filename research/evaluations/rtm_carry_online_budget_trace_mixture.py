"""R4277-4281. Learn two conditional reliabilities with one four-output read."""

import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_pulse as pulse
import rtm_carry_online_budget_reversal_trace as trace
import torch

base = trace.base.train
dual = base.dual
REGISTER = "ebd9a0822cbd68ec51d9e6c9230d3acf93880fa0"


def output(seed):
    return (
        dual.train.ROOT
        / f"rtm-autoresearch-{4277 + dual.train.SEEDS.index(seed)}-conflict.npz"
    )


def rates(z):
    shift = (z[..., 2:3] - z[..., 3:4]) / 2
    return base.ratio(torch.stack([z[..., :2], z[..., :2] + shift], -1))


def packed(b, c, r):
    return ((c * r[..., None, :]).sum(-1) * r - b * r).sum()


def coefficients(first, second, ab, y, w, u, v, seed):
    move = ab + 0.8 * (second - ab) - first
    assert not np.where(np.arange(64) < u[:, None, None], move, 0).any()
    degree = trace.conflict(move)
    h, path, k = np.where((move != 0) & (w[..., None] > 0))
    d = move[h, path, k]
    target = y[h, k] - first[h, path, k]
    weight = w[h, path]
    H = degree[h, path, k]
    basis = np.stack((1 - H, H), axis=1)
    ix = (h, ((v[h] > u[h]) & (k >= v[h])).astype(int), path, (d < 0).astype(int))
    b = np.zeros((256, 2, 9, 2, 2))
    c = np.zeros((*b.shape, 2))
    np.add.at(b, ix, (2 * weight * target * d)[:, None] * basis)
    np.add.at(
        c, ix, (weight * d**2)[:, None, None] * basis[:, :, None] * basis[:, None, :]
    )
    np.testing.assert_allclose(c, c.swapaxes(-2, -1), atol=1e-14, rtol=0)
    z = torch.tensor(
        np.random.default_rng(seed).normal(size=(256, 2, 9, 4)), requires_grad=True
    )
    compact = packed(torch.from_numpy(b), torch.from_numpy(c), rates(z))
    row = z[ix[:3]]
    pos = row[torch.arange(len(row)), ix[3]]
    shifted = pos + (row[:, 2] - row[:, 3]) / 2
    gate = torch.from_numpy(H)
    r = 1 + (1 - gate) * pos.tanh().clamp_max(0) + gate * shifted.tanh().clamp_max(0)
    loss = (
        torch.from_numpy(weight)
        * (
            (torch.from_numpy(target) - torch.from_numpy(d) * r).square()
            - torch.from_numpy(target**2)
        )
    ).sum()
    grad = torch.autograd.grad(loss, z)[0]
    other = torch.autograd.grad(compact, z)[0]
    torch.testing.assert_close(loss, compact, atol=1e-12, rtol=0)
    torch.testing.assert_close(grad, other, atol=1e-14, rtol=0)
    return b, c, [float(abs(loss - compact).detach()), float(abs(grad - other).max())]


def material():
    (x, keep, old_b, old_c), locks, features = base.prior.prepare()
    data, _ = dual.fit.inputs()
    linear = []
    mass = []
    audit = []
    shares = []
    for i in range(5):
        u = data["arrival"][i]
        v = data["nextStep"][i]
        with np.load(dual.base.calibration.past.output(i)) as f:
            starts = np.where(
                np.arange(64) >= u[None, :, None, None], f["cross"][0], 0.0
            )
        p, q, w = data["first"][i], data["second"][i], data["weight"][i, :, 0]
        move = starts + 0.8 * (q - starts) - p
        conflict = trace.conflict(move)
        exposed = w[..., None] * move**2
        shares.append(float(exposed[conflict > 0].sum() / exposed.sum()))
        for t in range(2):
            b, c, errors = coefficients(
                p[t],
                q[t],
                starts[t],
                data["targets"][i],
                w[t],
                u,
                v,
                427701 + 2 * i + t,
            )
            linear.append(b)
            mass.append(c)
            audit.append(errors)
    b = torch.from_numpy(np.concatenate(linear))
    c = torch.from_numpy(np.concatenate(mass))
    torch.testing.assert_close(b.sum(-1), old_b, atol=1e-14, rtol=0)
    torch.testing.assert_close(c.sum((-1, -2)), old_c, atol=1e-14, rtol=0)
    assert not b[~keep].any() and not c[~keep].any() and keep.sum() * 9 == 32742
    return ((x, keep, b, c), locks, features), {
        "maxError": np.max(audit, axis=0).tolist(),
        "shares": shares,
    }


def prepare():
    return material()[0]


def loss(reader, items, kind, w, group):
    x, keep, b, c = items
    mask = keep[group]
    rows = x[group][mask].reshape(-1, 2, 8)
    z = pulse.read(reader, rows, w, kind)
    out = rates(z).reshape(-1, 9, 2, 2)
    return packed(b[group][mask], c[group][mask], out) / len(group), len(rows)


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "--check":
        print(material()[1])
    else:
        with (
            patch.object(dual, "SLOTS", pulse.SLOTS),
            patch.object(dual, "prepare", prepare),
            patch.object(dual, "initial", pulse.initial),
            patch.object(dual, "read", pulse.read),
            patch.object(dual, "verify", pulse.verify),
            patch.object(dual, "loss", loss),
            patch.object(dual, "output", output),
        ):
            dual.run(sys.argv[1])
