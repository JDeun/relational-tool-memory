"""R3187–3188. Derive delayed second-choice utilities on the original training set."""

import numpy as np
import rtm_carry_online_current_second_rank as rank
import torch

panel = rank.panel
prior = rank.rank.data
old = prior.old
model = rank.rank.model
PATH = rank.PATH.with_name("rtm-autoresearch-3188-second-train.npz")


def prepare():
    assert (
        model.sha(old.data.PATH) == old.SOURCE
        and model.sha(old.inputs.PATH) == old.data.SOURCE
    )
    assert model.sha(rank.rank.PATH) == rank.WEIGHT
    with (
        np.load(rank.rank.PATH) as ref,
        np.load(prior.PATH) as f,
        np.load(old.data.PATH) as g,
    ):
        assert model.sha(prior.PATH) == str(ref["train"])
        steps, flips, grid, x = f["steps"], f["flips"], f["grid"], g["x"]
    first = 3 - grid[:, :, 3, ::-1, 0].argmax(-1)
    assert (steps[:, 3] + 2 <= steps[:, 5]).all()
    target = old.inputs.pair.base.training_targets().numpy()
    rows = []
    for i, ((args, slots, bits), mask) in enumerate(
        zip(old.inputs.timeline.training_rows(), flips, strict=True)
    ):
        np.testing.assert_array_equal(steps[i], args[3])
        original = int(bits @ (1 << np.arange(8)))
        tree = old.mix.tree.tree(args, slots)
        main = old.mix.integrate(tree, steps[i, None], panel.WEIGHTS[None])[0]
        base, branches = old.trial.paths(
            tree, main, 0, steps[i], original, mask, panel.WEIGHTS
        )
        when = steps[i, 3] + 2
        one = np.where(np.arange(64) >= when, branches[1, np.arange(9), first[i]], base)
        g, _, pairs, err = panel.row(
            tree,
            steps[i],
            original ^ mask,
            mask,
            np.stack([first[i]] * 2),
            base,
            np.stack([one] * 2),
        )
        np.testing.assert_array_equal(g[0], g[1])
        np.testing.assert_array_equal(pairs[0], pairs[1])
        late = np.arange(64) >= steps[i, 5] + 2
        gain = (one[:, None] - target[i]) ** 2 - (pairs[0] - target[i]) ** 2
        assert not gain[..., ~late].any()
        reward = gain.sum(-1)
        np.testing.assert_allclose(
            reward[np.arange(9), first[i]], 0, atol=1e-11, rtol=0
        )
        receipt = rank.data.receipt(tree, steps[i], original ^ mask)
        rows.append((g[0], receipt, reward, err))
        if (i + 1) % 32 == 0:
            print(i + 1, flush=True)
    g, rec, reward, err = map(np.stack, zip(*rows, strict=True))
    j = np.arange(4)
    np.testing.assert_allclose(rec[:, :, :4], grid[:, :, j, j, 0], rtol=0, atol=1e-12)
    features = rank.features(x, steps, rec, g)
    valid = panel.IDS != first[..., None]
    live = features[valid].reshape(128, 9, 5, 2, 8)
    for i in range(1, 9):
        equal = flips[:, :i] % 64 == flips[:, i : i + 1] % 64
        assert not (
            (abs(live[:, :i] - live[:, i : i + 1]).max((-1, -2, -3)) > 1e-12) & equal
        ).any()
    return {
        "x": live,
        "reward": reward[valid].reshape(128, 9, 5),
        "first": first,
        "errors": err,
        "source": np.array(model.sha(prior.PATH)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
