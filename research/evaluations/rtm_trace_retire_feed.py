"""R6046. Add temporary and permanent loss of predictability to training, with paired controls."""

import json

import numpy as np
import rtm_trace_feed as prior

data = prior.data
io = data.io
PINS = prior.PINS
REG = "6d0f7132ad199f805e9db4d65cf8745c8a1512b3"
DEST = data.data.file(6046, "retire-feed")
N = 256
WORLDS = prior.WORLDS + ("lossReturn",)
MODELS = prior.MODELS


def training_counts(v, part, seed):
    rng = np.random.default_rng(seed)
    state = v[part + "_state"][0].copy()
    n = len(state)
    picks = rng.permutation(n)
    start = rng.integers(8, 17, n)
    start[picks[n // 2 :]] = 24
    end = np.full(n, 24)
    brief = picks[: n // 4]
    end[brief] = start[brief] + rng.integers(4, 8, n // 4)
    active = (np.arange(24) >= start[:, None]) & (np.arange(24) < end[:, None])
    # Preserve every loop result, so the training minibatches are identical.
    change = active[..., None] & np.isin(state, [1, 2])
    state = np.where(change, rng.integers(1, 3, state.shape), state)
    counts = data.history(v, state, v[part + "_family"])["counts"]
    return counts


def training(v, part, seed):
    counts = training_counts(v, part, seed)
    y, ok = prior.targets(counts)
    np.testing.assert_array_equal(ok, prior.targets(v[part + "_counts"][0])[1])
    return prior.encode(v[part + "_keys"], counts)[ok], y[ok].astype(np.float32)


def held(v):
    r = data.sample(v, 604603, N, True)
    state = r["state"][0].copy()
    error = r["error"][0].copy()
    error[:, 8:16] = 0.5
    # Use the same outage draws in overlapping groups. Four extra
    # groups precede the permanent-loss scenario's onset.
    state[:, 12:16] = r["state"][3, :, 12:16]
    early = state[:, 8:12]
    changed = np.random.default_rng([604603, 8]).integers(1, 3, size=early.shape)
    early[:] = np.where(np.isin(early, [1, 2]), changed, early)
    fields = data.history(v, state, r["family"])
    for k, a in dict(state=state, error=error, **fields).items():
        r[k] = np.concatenate([r[k], a[None]])
    keys = np.tile(r["keys"], (len(WORLDS), 1, 1))
    return r, keys, r["counts"].reshape(-1, 24, 2)


def order():
    return np.random.default_rng(604604).permutation(len(WORLDS) * N * 24)


def report():
    v = io.load(data.DEST, PINS[6039])
    result = {"prompts": prior.PROMPTS}
    for part, seed in (("train", 604601), ("dev", 604602)):
        result[part + "X"], result[part + "Y"] = training(v, part, seed)
    _, keys, counts = held(v)
    x = prior.encode(keys, counts)
    result["query"] = x.reshape(-1, prior.WIDTH)[order()]
    rows = counts[:128].copy()
    rows[:, 11] = np.where(
        (prior.targets(rows)[0][:, 11] > 0.3)[:, None], [8, 0], [4, 4]
    )
    result["revision"] = np.stack(
        [
            x[:128, 12],
            prior.encode(keys[:128], rows)[:, 12],
            prior.encode(keys[:128], counts[:128].copy())[:, 12],
        ]
    )
    for i, name in enumerate(MODELS):
        old = io.load(data.data.file(6041 + i, "trace-" + name), PINS[6041 + i])
        for key, val in old.items():
            if key.startswith("inside_"):
                result[name + "_" + key.removeprefix("inside_")] = val
    return {
        "run": 6046,
        "registration": REG,
        "models": MODELS,
        "sources": [PINS[n] for n in (6039, 6040, 6041, 6042)],
        "revisions": json.loads(prior.DEST.read_text())["revisions"],
        "episodeWidth": prior.EP,
        "layout": "As R6040 with revised training and calibration labels, unseen queries, and original internal parameters for exact paired replay.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
