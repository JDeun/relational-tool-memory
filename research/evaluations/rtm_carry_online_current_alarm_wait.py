"""R2321–2322. Learn three waiting offsets on 128 histories, with no backbone scores."""

import itertools

import numpy as np
import rtm_carry_online_current_alarm_fallback as test

model = test.old.model
anchor = test.prev.fit.anchor
PATH = test.old.study.INPUT.with_name("rtm-autoresearch-2322-wait.npz")


def fit(offset, reward):
    assert offset.shape == (128, 9, 3) and reward.shape == (128, 9, 4)
    grid = np.array(list(itertools.product(np.arange(-4, 5) * 0.25, repeat=3)))
    hit = offset + grid[:, None, None, :] >= 0
    choices = np.where(hit.any(-1), hit.argmax(-1), 3)
    picked = np.take_along_axis(reward[None], choices[..., None], axis=-1)[..., 0]
    stop = reward[..., 3]
    for j in (2, 1, 0):
        stop = np.where(hit[..., j], reward[..., j], stop)
    np.testing.assert_array_equal(stop, picked)
    alive = np.ones_like(picked, dtype=bool)
    check = np.zeros_like(picked)
    for j in range(3):
        check += (alive & hit[..., j]) * reward[..., j]
        alive &= ~hit[..., j]
    check += alive * reward[..., 3]
    np.testing.assert_array_equal(check, picked)
    gain = picked @ test.W
    origin = np.flatnonzero(~grid.any(-1)).item()
    paired = gain - gain[origin]
    mean = paired.mean(-1)
    se = paired.std(axis=-1, ddof=1) / np.sqrt(len(offset))
    objective = mean - se
    assert np.isfinite(objective).all()
    best = np.lexsort((np.arange(len(grid)), (grid * grid).sum(-1), -objective))[0]
    return {
        "grid": grid,
        "selected": np.array(best),
        "shift": grid[best],
        "mean": mean,
        "se": se,
        "objective": objective,
        "gain": gain,
        "choices": choices[best].astype(np.int8),
    }


def train():
    data = anchor.reward
    source = test.prev.fit.SOURCE
    assert model.sha(data.data.PATH) == data.SOURCE and model.sha(data.PATH) == source
    assert model.sha(test.old.study.WEIGHTS) == test.old.study.LOCK
    with (
        np.load(data.data.PATH) as f,
        np.load(data.PATH) as r,
        np.load(test.old.study.WEIGHTS) as w,
    ):
        assert str(r["source"]) == data.SOURCE and str(w["source"]) == source
        assert r["errors"].max() < 1e-9
        risk = f["x"][..., :3, 0, 5]
        cut = float(w["cut"])
        reward = r["reward"][..., :4]
    offset = np.log((risk + 1e-5) / (cut + 1e-5))
    return {
        "risk": risk,
        "reward": reward,
        "cut": np.array(cut),
        "source": np.array(source),
        "features": np.array(data.SOURCE),
        "weights": np.array(test.old.study.LOCK),
        "pathWeights": test.W,
        **fit(offset, reward),
    }


if __name__ == "__main__":
    model.save(PATH, train())
