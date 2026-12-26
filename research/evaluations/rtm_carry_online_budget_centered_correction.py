"""R3925-3929. Reward corrections specific to the receiving history."""

import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_correction as original
import torch

dual = original.dual
LOCK = original.LOCK
cross = original.cross


def output(seed):
    return (
        cross.ROOT
        / f"rtm-autoresearch-{3925 + dual.train.SEEDS.index(seed)}-centered.npz"
    )


def prepare():
    (x, keep, b, c), locks, doc = original.prepare()
    # Consecutive blocks never cross trials, schedules or environments.
    labels = keep.numpy().reshape(5, 2, 8, 32, 2)
    assert labels[..., 0].all()
    np.testing.assert_array_equal(labels[:, 0], labels[:, 1])
    raw = b.numpy().reshape(5, 2, 8, 32, 2, 9, 2, 2)
    quadratic = c.numpy().reshape(raw.shape)
    result = np.zeros_like(raw)
    seen = np.zeros(labels.shape[:-1], int)
    rng = np.random.default_rng(392501)
    for i, j, k in np.ndindex(5, 2, 8):
        for update in (False, True):
            members = labels[i, j, k, :, 1] == update
            count = int(members.sum())
            if not count:
                continue
            seen[i, j, k, members] += 1
            old = raw[i, j, k, members]
            centered = old - old.mean(0)
            result[i, j, k, members] = centered
            np.testing.assert_allclose(centered.sum(0), 0, atol=1e-14, rtol=0)
            # A literal cyclic exchange of complete history signals averages out
            # the common linear reward. Its quadratic part stays on its own inputs.
            z = rng.uniform(-1, 1, old.shape[:-1])
            rates = np.stack([z.clip(max=0), z.clip(min=0)], -1)
            square = quadratic[i, j, k, members] * rates**2
            actual = (centered * rates - square).sum()
            moved = (
                sum((old * np.roll(rates, t, axis=0)).sum() for t in range(count))
                / count
            )
            expected = (old * rates - square).sum() - moved
            assert abs(actual - expected) < 1e-13
    assert (seen == 1).all()
    adjusted = torch.from_numpy(result.reshape(b.shape))
    assert not adjusted[~keep].any() and not torch.equal(b, adjusted)
    return (x, keep, adjusted, c), locks, doc


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(dual, "prepare", prepare),
        patch.object(dual, "loss", original.loss),
        patch.object(dual, "output", output),
    ):
        dual.run(sys.argv[1])
