"""R6067. Keep outage histories identical and test four possible returns."""

import numpy as np
import rtm_trace_suspend_plan as old

feed = old.feed
data = feed.data
io = feed.io
PINS = feed.PINS
REG = "839aa117d6e8da75d0663380ae6930b34a98e6fb"
N = 256
WORLDS = ("continuedLoss", "same", "opposite", "other")
MODELS = feed.MODELS
DEST = data.data.file(6067, "return-feed")


def held(table, *, seed=606701):
    r = data.sample(table, seed, N, True)
    # Use exactly the same loop failures, orientation draws and random quantiles.
    strong = r["error"][0, :, 16:] < 0.2
    other = r["error"][1, :, 16:] < 0.2
    if not ((strong.sum(-1) == 4).all() and ((strong != other).sum(-1) == 4).all()):
        raise ValueError("Unbalanced return")
    error = np.tile(r["error"][0:1], (4, 1, 1))
    error[:, :, 8:] = 0.5
    error[1:, :, 16:] = np.where(np.stack([strong, ~strong, other]), 0.09, 0.47)
    rng = np.random.default_rng([seed, 17])
    state = np.tile(r["state"][0:1], (4, 1, 1, 1))
    tail = state[:, :, 8:]
    dominant = rng.integers(0, 2, (N, 16, 1))
    wrong = rng.random((N, 16, 8)) < error[:, :, 8:, None]
    tail[:] = np.where(np.isin(tail, [1, 2]), 1 + (dominant ^ wrong), tail)
    keys = np.tile(r["keys"], (4, 1, 1))
    fields = data.history(table, state.reshape(-1, 24, 8), np.tile(r["family"], (4, 1)))
    for s in state[1:]:
        np.testing.assert_array_equal(s[:, :16], state[0, :, :16])
    if np.any(np.isin(r["high"], [1, 2]).sum(-1) < 80):
        raise ValueError("Slack check")
    return (
        {
            "keys": r["keys"],
            "family": r["family"],
            "high": r["high"],
            "state": state,
            "error": error,
            **{k: v.reshape(4, N, 24, 2) for k, v in fields.items()},
        },
        keys,
        fields["counts"],
    )


def order():
    return np.random.default_rng(606702).permutation(4 * N * 8)


def report():
    _, k, c = held(io.load(data.DEST, PINS[6039]))
    prior = io.load(feed.DEST, PINS[6059])
    x = feed.pack(k, c)[:, 16:].reshape(4, N, 8, -1)
    for w in x[1:]:
        np.testing.assert_array_equal(w[:, 0], x[0, :, 0])
    v = {"query": x.reshape(-1, feed.WIDTH)[order()], "prompts": prior["prompts"]}
    for i, name in enumerate(MODELS):
        raw, _ = old.audit.archived(i)
        for key, val in raw.items():
            if key.startswith(("joint_", "outside_", "direct_")):
                v[name + "_" + key] = val
        for key, val in prior.items():
            if key.startswith(name + "_"):
                v[name + "_prior_" + key[len(name) + 1 :]] = val
    return {
        "run": 6067,
        "registration": REG,
        "sources": [PINS[n] for n in (6039, 6059, 6060, 6061)],
        "layout": "Shuffle of groups 17 to 24 only. Frozen parameters. No current labels.",
    }, v


if __name__ == "__main__":
    io.save(DEST, *report())
