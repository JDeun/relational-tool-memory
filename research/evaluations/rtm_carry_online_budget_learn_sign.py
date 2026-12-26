"""R4033-4037. Learn the sign of the first available trust correction."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_both_writes as both
import torch

dual = both.dual
LOCK = both.LOCK
cross = both.prior.cross


def output(seed):
    return (
        cross.ROOT
        / f"rtm-autoresearch-{4033 + dual.train.SEEDS.index(seed)}-learn-sign.npz"
    )


def objective(z, linear, mass):
    return mass * torch.logaddexp(z, -z) - linear * z


def prepare():
    (x, keep, _, _), locks, features = both.prepare()
    assert dual.model.sha(cross.PATH) == LOCK
    tables = np.array([r["beta"] for r in json.loads(cross.PATH.read_text())["folds"]])
    d, _ = dual.fit.inputs()
    u = d["arrival"][:5]
    v = d["nextStep"][:5]
    a = d["first"][:5]
    q = d["second"][:5]
    target = d["targets"][:5, None, :, None, :]
    weight = d["weight"][:5, :, 0]
    time = np.arange(64)
    live = time >= u[..., None]
    late = (v > u)[..., None] & (time >= v[..., None])
    age = (time - np.where(late, v[..., None], u[..., None])).clip(0)
    start = []
    for i in range(5):
        with np.load(dual.base.calibration.past.output(i)) as f:
            start.append(f["cross"][0])
    ab = np.where(live[:, None, :, None], np.stack(start), 0.0)
    delta = ab + 0.8 * (q - ab) - a
    keys = 2 * (age + 64 * late)[:, None, :, None] + (delta > 0)
    b = tables[np.arange(5)[:, None, None, None, None], keys]
    reward = 2 * delta * (target - a - b * delta)
    assert np.isin(target, [0, 1]).all()
    assert not np.where(live[:, None, :, None], 0, reward).any()
    linear = np.zeros((5, 2, 256, 2, 9, 2))
    mass = np.zeros_like(linear)
    rng = np.random.default_rng(403301)
    for j, interval in enumerate((live & ~late, late)):
        for k, side in enumerate((delta > 0, delta <= 0)):
            r = reward * interval[:, None, :, None] * side
            signed = weight * r.sum(-1)
            size = weight * abs(r).sum(-1)
            linear[:, :, :, j, :, k] = signed
            mass[:, :, :, j, :, k] = size
            z = rng.normal(size=size.shape)
            logits = -2 * np.sign(r) * z[..., None]
            direct = weight * (abs(r) * np.logaddexp(0, logits)).sum(-1)
            grad = weight * (-2 * r / (1 + np.exp(-logits))).sum(-1)
            probe = torch.tensor(z, requires_grad=True)
            value = objective(probe, torch.from_numpy(signed), torch.from_numpy(size))
            value.sum().backward()
            np.testing.assert_allclose(
                value.detach().numpy(), direct, atol=1e-14, rtol=0
            )
            np.testing.assert_allclose(probe.grad.numpy(), grad, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        linear.sum((3, 5)), weight * reward.sum(-1), rtol=0, atol=1e-14
    )
    lin, total = [
        torch.from_numpy(arr.reshape(2560, 2, 9, 2)) for arr in (linear, mass)
    ]
    assert not total[~keep].any() and (abs(lin) <= total + 1e-14).all()
    return (x, keep, lin, total), locks, features


def loss(reader, items, kind, w, group):
    x, keep, lin, total = items
    mask = keep[group]
    rows = x[group][mask].reshape(-1, 2, 8)
    z = dual.read(reader, rows, w, kind).reshape(-1, 9, 2)
    cost = objective(z, lin[group][mask], total[group][mask]).sum() / len(group)
    return cost, len(rows)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(dual, "prepare", prepare),
        patch.object(dual, "loss", loss),
        patch.object(dual, "output", output),
        patch.object(dual, "predict", both.checked),
    ):
        dual.run(sys.argv[1])
