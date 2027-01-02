"""R4145-4149. Remove the clock-common reward in proportion to exposure."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_centered_correction as prior
import torch

base = prior.original
cross = base.cross
dual = base.dual
LOCK = base.LOCK


def output(seed):
    return (
        cross.ROOT
        / f"rtm-autoresearch-{4145 + dual.train.SEEDS.index(seed)}-exposure.npz"
    )


def coefficients(d, tables, i, t, start):
    u, v = d["arrival"][i], d["nextStep"][i]
    a = d["first"][i, t]
    q = d["second"][i, t]
    w = d["weight"][i, t, 0]
    target = d["targets"][i]
    move = start + 0.8 * (q - start) - a
    h, p, k = np.where(
        (move != 0) & (w[..., None] > 0) & (np.arange(64) >= u[:, None, None])
    )
    delta = move[h, p, k]
    weights = w[h, p]
    late = (v[h] > u[h]) & (k >= v[h])
    stage = late.astype(int)
    age = k - np.where(late, v[h], u[h])
    side = (delta < 0).astype(int)
    cell = 2 * (age + 64 * stage) + (delta > 0)
    key = 256 * (h // 32) + cell
    assert min(age) >= 0 and max(cell) < 256
    b = tables[i, cell]
    residual = target[h, k] - a[h, p, k] - b * delta
    m = weights * delta**2
    r = 2 * weights * delta * residual
    total = np.bincount(key, m)
    linear = np.bincount(key, r)
    assert (total[key] > 0).all()
    centered = r - m / total[key] * linear[key]
    err = float(abs(np.bincount(key, centered)).max())
    assert err < 1e-12
    # Aggregate separately for positive and negative correction coefficients.
    ix = (h, stage, p, side)
    left = np.zeros((256, 2, 9, 2, 2))
    right = np.zeros_like(left)
    for branch, scale in enumerate((b, 1 - b)):
        np.add.at(left[..., branch], ix, centered * scale)
        np.add.at(right[..., branch], ix, m * scale**2)
    assert not left[right == 0].any()
    # Verify the loss and raw score gradient by projecting the correction itself
    # against each clock cell, independently of the residual subtraction above.
    rng = np.random.default_rng(414501 + 2 * i + t)
    z = torch.tensor(rng.normal(size=left.shape[:-1]), requires_grad=True)
    signal = z.tanh()
    parts = torch.stack([signal.clamp_max(0), signal.clamp_min(0)], -1)
    packed = (
        torch.from_numpy(right) * parts.square() - torch.from_numpy(left) * parts
    ).sum()
    s = signal[ix]
    change = s * torch.where(s < 0, torch.from_numpy(b), torch.from_numpy(1 - b))
    mass = torch.from_numpy(m)
    groups = torch.from_numpy(key)
    sums = torch.zeros(len(total), dtype=z.dtype).index_add(0, groups, mass * change)
    shared = sums[groups] / torch.from_numpy(total[key])
    raw = (mass * change.square() - torch.from_numpy(r) * (change - shared)).sum()
    g1 = torch.autograd.grad(packed, z, retain_graph=True)[0]
    g2 = torch.autograd.grad(raw, z)[0]
    checks = [err, float(abs(packed - raw).detach()), float(abs(g1 - g2).max())]
    assert max(checks) < 1e-12
    return left, right, checks


def material():
    (x, keep, old, c), locks, features = prior.prepare()
    assert dual.model.sha(cross.PATH) == LOCK
    folds = json.loads(cross.PATH.read_text())["folds"]
    tables = np.asarray([f["beta"] for f in folds])
    assert tables.shape == (5, 256)
    d, _ = dual.fit.inputs()
    left = np.zeros((5, 2, 256, 2, 9, 2, 2))
    right = np.zeros_like(left)
    errors = []
    for i in range(5):
        with np.load(dual.base.calibration.past.output(i)) as f:
            starts = f["cross"][0]
        for t in range(2):
            left[i, t], right[i, t], e = coefficients(d, tables, i, t, starts[t])
            errors.append(e)
    b, check = [torch.from_numpy(a.reshape(c.shape)) for a in (left, right)]
    torch.testing.assert_close(c, check, rtol=0, atol=1e-14)
    assert not b[~keep].any() and not b[c == 0].any()
    assert not torch.equal(b, old)
    support = keep[..., None, None, None].expand_as(old)
    zero = (c == 0) & support
    stats = {
        "maxCellLossGradient": np.max(errors, axis=0).tolist(),
        "maxQuadratic": float(abs(c - check).max()),
        "usedCoefficients": int(support.sum()),
        "zeroQuadratic": int(zero.sum()),
        "previousNonzeroAtZero": int((old[zero] != 0).sum()),
        "newNonzeroAtZero": int((b[zero] != 0).sum()),
        "previousAbsoluteShare": float(abs(old[zero]).sum() / abs(old).sum()),
    }
    return ((x, keep, b, c), locks, features), stats


def prepare():
    return material()[0]


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "--audit":
        print(json.dumps(material()[1], sort_keys=True, indent=2, allow_nan=False))
    else:
        with (
            patch.object(dual, "prepare", prepare),
            patch.object(dual, "loss", base.loss),
            patch.object(dual, "output", output),
        ):
            dual.run(sys.argv[1])
