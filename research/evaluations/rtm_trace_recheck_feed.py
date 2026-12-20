"""R6073. Fresh matched histories for prior-versus-uniform revalidation."""

import numpy as np
import rtm_trace_return_feed as prior

REG = "9124d10ba66633dbaca1cce59849029f9b3febad"
PINS = prior.PINS
io = prior.io
data = prior.data
MODELS = prior.MODELS
WORLDS = prior.WORLDS
N = prior.N
DEST = data.data.file(6073, "recheck-feed")


def held(table):
    return prior.held(table, seed=607301)


def order():
    return np.random.default_rng(607302).permutation(4 * N * 8)


def report():
    _, keys, counts = held(io.load(data.DEST, PINS[6039]))
    x = prior.feed.pack(keys, counts)[:, 16:].reshape(4, N, 8, -1)
    for w in x[1:]:
        np.testing.assert_array_equal(w[:, 0], x[0, :, 0])
    original = io.load(prior.DEST, PINS[6067])
    # Replace all earlier histories. Only the frozen parameters and prompts stay.
    original["query"] = x.reshape(-1, prior.feed.WIDTH)[order()]
    return {
        "run": 6073,
        "registration": REG,
        "sources": [PINS[n] for n in (6039, 6067)],
        "layout": "Frozen R6067 parameters and prompts. New shuffled causal prefixes for groups 17 through 24.",
    }, original


if __name__ == "__main__":
    io.save(DEST, *report())
