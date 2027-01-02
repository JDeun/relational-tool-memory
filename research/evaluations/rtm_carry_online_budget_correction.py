"""R3882-3886. Correct a training-only direction table with two internal outputs."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_cross_fit as cross
import rtm_carry_online_budget_direction_reader as direction
import torch

dual = direction.dual
LOCK = "f600866099c59c0b10cb175ec3d7bb98af6f289ec4e488e86775301a0279bc4d"


def output(seed):
    return (
        cross.ROOT
        / f"rtm-autoresearch-{3882 + dual.train.SEEDS.index(seed)}-correction.npz"
    )


def prepare():
    (x, keep, _, _), locks, doc = direction.prepare()
    assert dual.model.sha(cross.PATH) == LOCK
    folds = json.loads(cross.PATH.read_text())["folds"]
    assert len(folds) == 5
    for i, row in enumerate(folds):
        assert row["excluded"] == i and row["training"] == [
            k for k in range(5) if k != i
        ]
    table = np.array([row["beta"] for row in folds])
    assert table.shape == (5, 256) and np.all((table >= 0) & (table <= 1))
    d, _ = dual.fit.inputs()
    u = d["arrival"][:5]
    v = d["nextStep"][:5]
    a = d["first"][:5]
    q = d["second"][:5]
    target = d["targets"][:5, None, :, None, :]
    weight = d["weight"][:5, :, 0]
    starts = []
    for i in range(5):
        with np.load(dual.base.calibration.past.output(i)) as f:
            starts.append(f["cross"][0])
    time = np.arange(64)
    live = time >= u[..., None]
    right = (v > u)[..., None] & (time >= v[..., None])
    ab = np.where(live[:, None, :, None], np.stack(starts), 0.0)
    delta = ab + 0.8 * (q - ab) - a
    age = time - np.where(right, v[..., None], u[..., None])
    event = age.clip(0) + 64 * right
    keys = 2 * event[:, None, :, None] + (delta > 0)
    baseline = table[np.arange(5)[:, None, None, None, None], keys]
    reference = a + baseline * delta
    b = np.empty((5, 2, 256, 2, 9, 2, 2))
    c = np.empty_like(b)
    for side, scale in enumerate((baseline, 1 - baseline)):
        change = scale * delta
        for j, interval in enumerate((live & ~right, right)):
            for k, which in enumerate((delta > 0, delta <= 0)):
                diff = change * interval[:, None, :, None] * which
                b[:, :, :, j, :, k, side] = weight * (
                    2 * (target - reference) * diff
                ).sum(-1)
                c[:, :, :, j, :, k, side] = weight * (diff**2).sum(-1)
    for pair in ((0, 0), (-1, -1), (1, 1), (-0.42, 0.27), (0.53, -0.9)):
        z = np.where(delta > 0, *pair)
        rate = np.where(z < 0, baseline * (1 + z), baseline + z * (1 - baseline))
        actual = weight * (
            (target - reference) ** 2 - (target - (a + rate * delta)) ** 2
        ).sum(-1)
        s = np.array(pair, dtype=float)
        parts = np.stack([s.clip(max=0), s.clip(min=0)], -1)
        calc = (b * parts - c * parts**2).sum((3, 5, 6))
        np.testing.assert_allclose(calc, actual, rtol=0, atol=1e-14)
    b, c = [torch.from_numpy(z.reshape(2560, 2, 9, 2, 2)) for z in (b, c)]
    assert not b[~keep].any() and not c[~keep].any()
    return (x, keep, b, c), [*locks, LOCK], doc


def loss(reader, items, kind, w, group):
    x, keep, b, c = items
    mask = keep[group]
    rows = x[group][mask].reshape(-1, 2, 8)
    signed = dual.read(reader, rows, w, kind).tanh().reshape(-1, 9, 2)
    zero = torch.zeros_like(signed)
    factors = torch.stack(
        [torch.where(signed < 0, signed, zero), torch.where(signed < 0, zero, signed)],
        -1,
    )
    result = (c[group][mask] * factors.square() - b[group][mask] * factors).sum() / len(
        group
    )
    return result, len(rows)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(dual, "prepare", prepare),
        patch.object(dual, "loss", loss),
        patch.object(dual, "output", output),
    ):
        dual.run(sys.argv[1])
