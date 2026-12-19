"""R2354. Select one subunit mixture per reader on delayed training rewards only."""

from itertools import product

import numpy as np
import rtm_carry_online_current_alarm_training as frozen
import torch

fit, bound = frozen.fit, frozen.bound
test = fit.test
info = bound.score.train.info
PATH = frozen.PATH.with_name("rtm-autoresearch-2354-calibration.npz")
LOCK = "b8a969d28db893596be1b72d27280a15c0f5980711f0307b790a6432733a8c0c"
GRID = (
    np.array([c for c in product(range(5), repeat=7) if sum(c) == 4], dtype=float) / 4
)


def basis(tokens, p, q):
    assert tokens.shape == p.shape == q.shape and tokens.shape[-1] == 4
    return np.concatenate(
        [
            tokens,
            (tokens * p).sum(-1, keepdims=True),
            (tokens * q).sum(-1, keepdims=True),
            np.zeros_like(tokens[..., :1]),
        ],
        -1,
    )


def choose(gain):
    delta = gain - gain[0]
    mean = delta.mean(-1)
    se = delta.std(-1, ddof=1) / np.sqrt(delta.shape[-1])
    obj = mean - se
    best = np.lexsort((np.arange(len(GRID)), -GRID[:, -1], -obj))[0]
    return mean, se, obj, best


def search(b, offset, reward):
    z = offset + 2 * np.tanh(np.einsum("...k,sk->s...", b, GRID))
    j = test.old.decisions(z)
    picked = np.take_along_axis(reward[None], j[..., None], axis=-1)[..., 0]
    check = reward[..., 3]
    for i in (2, 1, 0):
        check = np.where(z[..., i] >= 0, reward[..., i], check)
    np.testing.assert_array_equal(picked, check)
    np.testing.assert_array_equal(j[0], test.old.decisions(offset))
    gain = picked @ test.W
    return j.astype(np.uint8), gain, *choose(gain)


def train():
    assert (
        fit.model.sha(frozen.PATH) == LOCK and fit.model.sha(info.PATH) == bound.INPUT
    )
    x, reward, cut = frozen.train_data()
    assert x.shape == (128, 9, 3, 2, 8) and reward.shape == (128, 9, 4)
    with np.load(info.PATH) as f:
        v = info.value(f["joint"])
        np.testing.assert_array_equal(v, f["value"])
        tau = info.quantile(v.sum(-1), 0.5)
        assert float(f["tau"]) == tau
        q = info.weights(v, tau)
    p = fit.masses(torch.from_numpy(x)).numpy()
    offset = np.log((x[..., 0, 5] + 1e-5) / (cut + 1e-5))
    with np.load(frozen.PATH) as f:
        assert tuple(f["names"]) == frozen.NAMES
        assert str(f["source"]) == bound.LOCK
        rows = [search(basis(v, p, q), offset, reward) for v in f["tokens"]]
    names = ("review", "gain", "mean", "se", "objective", "index")
    stats = dict(zip(names, map(np.stack, zip(*rows, strict=True)), strict=True))
    assert np.isfinite(stats["objective"]).all() and GRID.shape == (210, 7)
    return dict(
        source=np.array(LOCK),
        names=np.array(frozen.NAMES),
        grid=GRID,
        coeff=GRID[stats["index"]],
        **stats,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    output = train()
    fit.model.save(PATH, output)
    for k, c, m, se, i in zip(
        frozen.NAMES,
        output["coeff"],
        output["mean"],
        output["se"],
        output["index"],
        strict=True,
    ):
        print(k, i, c, m[i], se[i])
