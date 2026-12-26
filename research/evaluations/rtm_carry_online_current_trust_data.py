"""R2412. Response-conditioned trust for one identical verification per policy."""

import numpy as np
import rtm_carry_online_current_rank_score as score
import torch

rank = score.data
old = rank.old
model = score.model
PATH = rank.PATH.with_name("rtm-autoresearch-2412-trust.npz")


def features(x, grid, steps, flips):
    live, _, e = rank.inputs(x, grid, steps)
    # Decide using only information available before verification.
    j = np.stack([t - e[..., rank.T == t][..., ::-1].argmax(-1) for t in range(4)], -1)
    row = np.arange(4)
    idx = row * (row + 1) // 2 + j
    h, p = np.indices(j.shape[:2])
    chosen = live[h[..., None], p[..., None], idx].copy()
    r = chosen[..., 1, :]
    prob = r[..., 3].copy()
    # Only available once the response arrives. The selected record stays fixed.
    wrong = (flips[..., None] >> j) & 1
    r[..., 2] = prob
    r[..., 3] = wrong
    r[..., 4] = wrong - prob
    assert abs(chosen).max() <= 1 + 1e-12
    rank.audit(chosen[:, :, rank.T], flips)
    rank.audit(j[:, :, rank.T], flips)
    return chosen, j, idx


def values(base, confirmed, y, when):
    d = np.where(np.arange(64) >= when[..., None] + 2, confirmed - base, 0.0)
    g = ((base - y) ** 2 - (base + d - y) ** 2).sum(-1)
    size = (d * d).sum(-1)
    for a in [0.0, 0.25, 0.5, 0.89, 1.0]:
        gain = ((base - y) ** 2 - (base + a * d - y) ** 2).sum(-1)
        np.testing.assert_allclose(gain, a * g + a * (1 - a) * size, atol=1e-12, rtol=0)
    return g, size


def prepare():
    assert (
        model.sha(rank.PATH) == score.TRAIN and model.sha(old.data.PATH) == old.SOURCE
    )
    assert model.sha(score.previous.memory.PATH) == score.previous.LOCK
    with (
        np.load(rank.PATH) as f,
        np.load(old.data.PATH) as src,
        np.load(score.previous.memory.PATH) as dev,
    ):
        steps, flips = f["steps"], f["flips"]
        x, j, idx = features(src["x"], f["grid"], steps, flips)
        tx, tj, _ = features(src["test_x"], dev["grid"], dev["steps"], dev["flips"])
        g = np.take_along_axis(f["reward"], idx, -1)
    prior = old.mix.priors()[-1]
    y = old.inputs.pair.base.training_targets().numpy()
    sizes = []
    for i, ((args, slots, bits), mask) in enumerate(
        zip(old.inputs.timeline.training_rows(), flips, strict=True)
    ):
        np.testing.assert_array_equal(steps[i], args[3])
        original = int(bits @ (1 << np.arange(8)))
        tree = old.mix.tree.tree(args, slots)
        main = old.mix.integrate(tree, steps[i, None], prior[None])[0]
        base, branches = old.trial.paths(tree, main, 0, steps[i], original, mask, prior)
        q = branches[1, np.arange(len(mask))[:, None], j[i]]
        gain, d = values(base[:, None], q, y[i], steps[i, :4])
        np.testing.assert_allclose(gain, g[i], atol=1e-12, rtol=0)
        sizes.append(d)
        if (i + 1) % 32 == 0:
            print(i + 1, flush=True)
    return {
        "train": np.array(score.TRAIN),
        "development": np.array(score.previous.LOCK),
        "x": x,
        "test_x": tx,
        "j": j,
        "test_j": tj,
        "g": g,
        "d": np.stack(sizes),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
