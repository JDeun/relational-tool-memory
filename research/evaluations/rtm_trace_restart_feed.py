"""R6053. Identical pre-onset history, identical outage, then paired recovery or continued loss."""

import json

import numpy as np
import rtm_trace_retire_feed as base

data = base.data
io = base.io
PINS = base.PINS
REG = "d3e194c19b2dec06e63c163d817f5e8f628cdc71"
DEST = data.data.file(6053, "restart-feed")
N = 512
MODELS = base.MODELS


def order():
    return np.random.default_rng(605302).permutation(2 * N * 8)


def paired(table):
    v = data.sample(table, 605301, N, True)
    state = v["state"][[3, 0]].copy()
    state[1, :, :16] = state[0, :, :16]
    first = state[0, :, 8:12]
    new = np.random.default_rng([605301, 8]).integers(1, 3, size=first.shape)
    state[:, :, 8:12] = np.where(np.isin(first, [1, 2]), new, first)
    np.testing.assert_array_equal(state[0, :, :16], state[1, :, :16])
    np.testing.assert_array_equal(np.isin(state[0], [1, 2]), np.isin(state[1], [1, 2]))
    if np.isin(v["high"], [1, 2]).sum(-1).min() < 80:
        raise ValueError("Expected one displaced repair for each share")
    families = np.tile(v["family"], (2, 1))
    fields = data.history(table, state.reshape(-1, 24, 8), families)
    return {
        "state": state,
        "keys": v["keys"],
        "family": v["family"],
        "high": v["high"],
        "strong": v["error"][0, :, 16:] < 0.2,
        **{k: x.reshape(2, N, 24, -1) for k, x in fields.items()},
    }


def report():
    records = io.load(data.DEST, PINS[6039])
    r = paired(records)
    x = base.prior.encode(np.tile(r["keys"], (2, 1, 1)), r["counts"].reshape(-1, 24, 2))
    np.testing.assert_array_equal(x[:N, :17], x[N:, :17])
    result = {
        "prompts": base.prior.PROMPTS,
        "query": x[:, 16:].reshape(-1, 72)[order()],
    }
    for n, label, prefix in ((6041, "trace", "old"), (6047, "retire", "new")):
        for i, name in enumerate(MODELS):
            raw = io.load(data.data.file(n + i, label + "-" + name), PINS[n + i])
            for k, a in raw.items():
                if k.startswith(("inside_", "outside_")):
                    result[name + "_" + prefix + "_" + k] = a
    return {
        "run": 6053,
        "registration": REG,
        "models": MODELS,
        "sources": [PINS[j] for j in (6039, 6041, 6042, 6046, 6047, 6048)],
        "revisions": json.loads(base.DEST.read_text())["revisions"],
        "layout": "Randomly permuted terminal groups, past-only inputs. Both readers frozen. No evaluation outcomes.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
