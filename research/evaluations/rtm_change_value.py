"""Two real terminal uses, with the same prefix and possible replies for every policy."""

import base64
import copy
import sys

import numpy as np
from rtm_change_filter import Filter
from rtm_change_memory import Agent, fit
from rtm_change_trial import dump, pack
from rtm_change_world import Query, rng

VARIANTS = (
    "joint",
    "mute",
    "reverse",
    "solo",
    "skip",
    "external",
    "mixture",
    "independent",
)
SEEDS = (502103001, 502104001)


def world(seed, n=2048):
    gen = rng(seed, 8)
    size = 3 * n
    original = gen.uniform(0.08, 0.92, (size, 3))
    terminal = original.copy()
    idx = n + np.arange(n)
    terminal[idx, gen.integers(3, size=n)] = gen.uniform(0.08, 0.92, n)
    terminal[2 * n :] = np.roll(original[2 * n :], 1, axis=1)
    boundary = gen.integers(25, 40, size=size)
    probs = np.where(
        np.arange(42)[:, None, None] < boundary[None, :, None], original, terminal
    )
    bits = (rng(seed, 9).random(probs.shape) < probs).astype(np.int64)
    actions = rng(seed, 10).integers(3, size=(40, size))
    observed = np.take_along_axis(bits[:40], actions[:, :, None], 2)[:, :, 0]
    return actions, observed, bits[40:]


def advance(policy, mode, a, y):
    fresh = copy.deepcopy(policy)
    if isinstance(policy, Agent):
        fresh.record(a, y, final_mute=mode == "skip")
    else:
        fresh.record(a, y)
    return fresh.mean()


def prepare(models, mode, actions, outcomes):
    size = actions.shape[1]
    obj = (
        Filter(size, mode)
        if mode in ("mixture", "independent")
        else Agent(models, size, "joint" if mode == "skip" else mode)
    )
    count = np.zeros((size, 3))
    age = np.zeros_like(count)
    for a, y in zip(actions, outcomes, strict=True):
        obj.record(a, y)
        hot = np.arange(3) == a[:, None]
        age = (age + 1) * (~hot)
        count = 0.975 * count + hot
    q = obj.mean()
    r = np.empty((size, 3, 2, 3))
    for arm in range(3):
        for bit in range(2):
            r[:, arm, bit, :] = advance(
                obj, mode, np.full(size, arm), np.full(size, bit)
            )
    bonus = 0.27 / np.sqrt(1 + count) + 0.12 * np.minimum(age / 18, 1)
    np.testing.assert_array_equal(obj.mean(), q)
    return obj, q, r, bonus


def plans(q, r, bonus):
    fail, win = r[:, :, 0, :], r[:, :, 1, :]
    avg = (1 - q[:, :, None]) * fail + q[:, :, None] * win
    future = (1 - q) * fail.max(-1) + q * win.max(-1)
    info = future - avg.max(-1)
    assert info.min() >= -1e-12
    values = {
        "now": q,
        "full": q + future,
        "info": q + np.maximum(0, info),
        "bonus": q + bonus,
    }
    return {k: v.argmax(1) for k, v in values.items()}


def encode(x):
    return base64.b64encode(x.astype("<f8").tobytes()).decode()


def trial(models, mode, actions, outcomes, new_query):
    obj, q, r, bonus = prepare(models, mode, actions, outcomes)
    idx = np.arange(len(q))
    trace = {}
    for name, a in plans(q, r, bonus).items():
        use = new_query()
        y = use(a)
        after = advance(obj, mode, a, y)
        np.testing.assert_allclose(after, r[idx, a, y], atol=1e-7, rtol=0.0)
        b = after.argmax(1)
        assert np.array_equal(b, r[idx, a, y].argmax(1))
        z = use(b)
        assert use.used == 2
        trace[name] = pack((2 * a + y) * 6 + 2 * b + z)
    return {"q": encode(q), "r": encode(r), "final": trace}


def run(rep):
    seed = SEEDS[rep]
    models, training = fit(seed)
    a, y, table = world(seed)
    results = {m: trial(models, m, a, y, lambda: Query(table)) for m in VARIANTS}
    assert results["joint"] == results["external"]
    assert results["joint"]["q"] == results["skip"]["q"]
    return {
        "seed": seed,
        "train": training,
        "prefix": pack(2 * a + y),
        "results": results,
    }


if __name__ == "__main__":
    print(dump(run(int(sys.argv[1]))), end="")
