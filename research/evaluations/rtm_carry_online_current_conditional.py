"""R2158. Estimate delayed utility with trusted evidence on training histories only."""

import numpy as np
import rtm_carry_online_current_verified as trial
import torch

run = trial.run
data = run.data
model = run.model
inputs = trial.inputs
mix = trial.mix
SOURCE = "de90a995e4333a88d0cb8742acad64bff71f77769aeb1f9f55d385afdc31b7fd"
PATH = trial.PATH.with_name("rtm-autoresearch-2158-conditional-reward.npz")


def prepare():
    assert model.sha(data.PATH) == SOURCE and model.sha(inputs.PATH) == data.SOURCE
    with np.load(inputs.PATH) as f:
        flips, steps = f["flips"], f["steps"]
    y = inputs.pair.base.training_targets().numpy()
    reward = np.empty((128, 9, 8))
    prior = mix.priors()[-1]
    errors = []
    for i, ((args, slots, bits), masks) in enumerate(
        zip(inputs.timeline.training_rows(), flips, strict=True)
    ):
        np.testing.assert_array_equal(steps[i], args[3])
        original = int(bits @ (1 << np.arange(8)))
        tree = mix.tree.tree(args, slots)
        main = mix.integrate(tree, steps[i, None], prior[None])[0]
        base, branches = trial.paths(tree, main, 0, steps[i], original, masks, prior)
        reward[i] = data.reward(base[:, None], branches[1], y[i], steps[i])
        if i % 16 == 0:
            for row, j in ((0, 0), (4, 3), (8, 7)):
                seq, _ = inputs.twin.exact.filter_path(
                    args,
                    slots,
                    bits ^ mix.MASKS[masks[row]],
                    verified=(j, int(bits[j])),
                )
                errors.append(abs(seq[1] - branches[1, row, j]).max())
        if (i + 1) % 32 == 0:
            print("trained histories", i + 1, flush=True)
    assert len(errors) == 24 and max(errors) < 1e-9
    assert np.isfinite(reward).all()
    np.testing.assert_array_equal(
        reward.transpose(0, 2, 1)[steps >= 62], -data.review.PRICE
    )
    return {"source": np.array(SOURCE), "errors": np.array(errors), "reward": reward}


def load(lock):
    assert model.sha(PATH) == lock
    x, test, _, cut = run.fit.load(SOURCE)
    with np.load(PATH) as f:
        assert str(f["source"]) == SOURCE and f["errors"].max() < 1e-9
        reward = f["reward"]
        assert reward.shape == (128, 9, 8) and np.isfinite(reward).all()
    return x, test, torch.from_numpy(reward), cut


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
