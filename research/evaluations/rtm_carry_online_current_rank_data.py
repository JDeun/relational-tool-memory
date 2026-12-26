"""R2401–2403. Counterfactual delayed gains for every eligible past record."""

import numpy as np
import rtm_carry_online_current_conditional as old
import rtm_carry_online_current_recall as memory
import torch

model = old.model
SOURCE = "2384abc0453f9606df8b2388bd7c03e596c8e74ee34e5eb3a442bfe5bd91ce21"
PATH = old.PATH.with_name("rtm-autoresearch-2403-ranking.npz")
T, J = np.tril_indices(4)


def delayed_gain(base, verified, y, steps):
    assert verified.shape == (len(base), 8, 64) and base.shape == (len(base), 64)
    gain = (base[:, None, :] - y) ** 2 - (verified[:, J, :] - y) ** 2
    due = steps[T] + 2
    result = (gain * (np.arange(64) >= due[:, None])).sum(-1)
    # Reconstruct the full forecast before subtracting cumulative losses.
    pred = np.where(np.arange(64) >= due[:, None], verified[:, J, :], base[:, None, :])
    other = ((base - y) ** 2).sum(-1)[:, None] - ((pred - y) ** 2).sum(-1)
    np.testing.assert_allclose(result, other, rtol=0, atol=1e-12)
    return result


def inputs(x, grid, steps):
    # Observation j stays frozen. The relation is evaluated again at t >= j.
    a = x[:, :, J]
    current = x[:, :, T, 1]
    e, p0, p1, _ = np.moveaxis(grid[:, :, T, J], -1, 0)
    receipt = grid[:, :, J, J, 0]
    age = np.broadcast_to((steps[:, T] - steps[:, J])[:, None, :] / 63, e.shape)
    b = np.stack(
        [
            np.ones_like(e),
            age,
            receipt,
            e,
            p1 - p0,
            current[..., 2],
            current[..., 3],
            current[..., 1],
        ],
        -1,
    )
    live = np.stack([a[..., 0, :], b], -2)
    np.testing.assert_array_equal(live[..., 0, :], a[..., 0, :])
    assert np.isfinite(live).all() and abs(live).max() <= 1 + 1e-12
    return live, a, e


def audit(x, flips):
    for t in range(4):
        group = (16 * np.arange(len(flips))[:, None] + flips % (2 ** (t + 1))).ravel()
        _, first, index = np.unique(group, return_index=True, return_inverse=True)
        v = x[:, :, T == t].reshape(len(group), -1)
        np.testing.assert_allclose(v, v[first][index.ravel()], atol=1e-12, rtol=0)


def prepare():
    assert model.sha(old.PATH) == SOURCE and model.sha(old.data.PATH) == old.SOURCE
    assert model.sha(old.inputs.PATH) == old.data.SOURCE
    with np.load(old.inputs.PATH) as f:
        flips, steps = f["flips"], f["steps"]
    with np.load(old.PATH) as r, np.load(old.data.PATH) as f:
        x = f["x"]
        diag = r["reward"][..., :4] + old.data.review.PRICE
    y = old.inputs.pair.base.training_targets().numpy()
    prior = old.mix.priors()[-1]
    grids = []
    rewards = []
    errors = []
    for i, ((args, slots, bits), masks) in enumerate(
        zip(old.inputs.timeline.training_rows(), flips, strict=True)
    ):
        np.testing.assert_array_equal(steps[i], args[3])
        original = int(bits @ (1 << np.arange(8)))
        tree = old.mix.tree.tree(args, slots)
        main = old.mix.integrate(tree, steps[i, None], prior[None])[0]
        base, branches = old.trial.paths(
            tree, main, 0, steps[i], original, masks, prior
        )
        grid, checks = memory.prefix(tree, prior, 0, steps[i], original ^ masks)
        for t, j in zip(T, J, strict=True):
            e, p0, p1, _ = grid[:, t, j].T
            np.testing.assert_allclose(
                (1 - e) * p0 + e * p1, base[:, steps[i, t]], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                np.where((masks >> j) & 1, p1, p0),
                branches[1, :, j, steps[i, t]],
                atol=1e-12,
                rtol=0,
            )
        grids.append(grid)
        errors.append(checks)
        rewards.append(delayed_gain(base, branches[1], y[i], steps[i]))
        if (i + 1) % 32 == 0:
            print(i + 1, flush=True)
    reward = np.stack(rewards)
    np.testing.assert_allclose(reward[..., T == J], diag, rtol=0, atol=1e-12)
    grid = np.stack(grids)
    live, receipt, _ = inputs(x, grid, steps)
    audit(live, flips)
    audit(receipt, flips)
    print(
        "diagonal",
        abs(reward[..., T == J] - diag).max(),
        "verification",
        np.max(errors),
    )
    return {
        "source": np.array(SOURCE),
        "steps": steps,
        "flips": flips,
        "grid": grid,
        "reward": reward,
        "checks": np.stack(errors),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
