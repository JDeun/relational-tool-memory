"""R2471–2474. Fit post-verification weights on the 128 training histories."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_centered_score as parent
import torch

old = parent.old
data = old.data
source = data.old
model = parent.model
PAIRS = "6484767f6710b43e48cff41d897606c235bc1d07a0d5b425a0530d2595d2c8d7"
REF = "784ef8f520f2be1c18e796875316f87b4f022acb50084832d8e9e74d7d261f20"
READ = old.fit.READ
W = old.W
PATH = data.PATH.with_name("rtm-autoresearch-2474-revise.json")


def paths():
    assert model.sha(data.PATH) == old.SOURCE
    assert model.sha(data.rank.PATH) == data.score.TRAIN
    with np.load(data.PATH) as f, np.load(data.rank.PATH) as r:
        steps, flips = r["steps"], r["flips"]
        j, g, d = f["j"], f["g"], f["d"]
        wrong = f["x"][..., 1, 3]
        np.testing.assert_array_equal(wrong, (flips[..., None] >> j) & 1)
    prior = source.mix.priors()[-1]
    y = source.inputs.pair.base.training_targets().numpy().reshape(128, 64)
    b = []
    q = []
    for i, ((args, slots, bits), mask) in enumerate(
        zip(source.inputs.timeline.training_rows(), flips, strict=True)
    ):
        np.testing.assert_array_equal(steps[i], args[3])
        original = int(bits @ (1 << np.arange(8)))
        tree = source.mix.tree.tree(args, slots)
        main = source.mix.integrate(tree, steps[i, None], prior[None])[0]
        base, branches = source.trial.paths(
            tree, main, 0, steps[i], original, mask, prior
        )
        full = branches[1, np.arange(len(mask))[:, None], j[i]]
        b.append(base)
        q.append(full)
        if (i + 1) % 32 == 0:
            print(i + 1, flush=True)
    base = np.stack(b)[:, :, None, :]
    full = np.stack(q)
    when = steps[:, None, :4]
    target = y[:, None, None, :]
    gain, size = data.values(base, full, target, when)
    np.testing.assert_allclose(gain, g, atol=1e-12, rtol=0)
    np.testing.assert_allclose(size, d, atol=1e-12, rtol=0)
    return base, full, target, when, wrong


def features(base, full, when, stop, wrong):
    lag = np.arange(64) - when[..., None] - 2
    active = lag >= 0
    f = np.where(active, full, base)
    b = np.broadcast_to(base, f.shape)
    columns = [
        np.ones_like(b),
        stop[..., None] / 3.0,
        wrong[..., None],
        lag.clip(min=0) / 64.0,
        np.abs(f - b),
        np.abs(2 * b - 1),
        np.abs(2 * f - 1),
        (f - 0.5) * (b - 0.5) < 0,
    ]
    return np.stack(np.broadcast_arrays(*columns), axis=-1), f, active


def design(x, raw, dynamic):
    a = x if dynamic else x[..., :3]
    return np.concatenate([a, a * np.tanh(raw)[..., None, None]], axis=-1)


def solve(design, delta, residual):
    a = design.reshape(-1, design.shape[-1])
    x = a * delta.reshape(-1, 1)
    y = residual.reshape(-1)
    reg = 0.01 * np.sum(delta**2)
    assert reg > 0
    gram = x.T @ x + reg * np.eye(x.shape[1])
    theta = np.linalg.solve(gram, x.T @ y)
    assert np.isfinite(theta).all()
    assert np.max(abs(x.T @ (x @ theta - y) + reg * theta)) < 1e-10
    return theta


def fit(batch):
    base, full, y, when, wrong = batch
    x, f, _ = features(base, full, when, np.arange(4), wrong)
    assert x.shape == (128, 9, 4, 64, 8)
    w = np.sqrt(W)[None, :, None, None]
    delta = (f - base) * w
    residual = (y - f) * w
    assert model.sha(parent.fit.PATH) == PAIRS
    with np.load(parent.fit.PATH) as datafile:
        scores = datafile["train_scores"]
        assert tuple(datafile["names"]) == READ
    policies = {}
    for dynamic in [False, True]:
        for k, r in zip(READ, scores, strict=True):
            a = design(x, r, dynamic)
            theta = solve(a, delta, residual)
            if k == "relationOff":
                assert not theta[len(theta) // 2 :].any()
            policies[("live_" if dynamic else "fixed_") + k] = theta.tolist()
    return {"run": 2474, "source": old.SOURCE, "pairs": PAIRS, "weights": policies}


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = fit(paths())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
