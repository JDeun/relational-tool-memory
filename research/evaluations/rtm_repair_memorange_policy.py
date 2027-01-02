"""R7593. Choices available before observing which latent rule was correct."""

import numpy as np
import rtm_repair_memorenew_policy as audit
import rtm_repair_memosigned_policy as prior

io, PINS = prior.io, prior.PINS
REG = "350cc2995d883a400543748e6448ca9acb967e94"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorange-{label}.json"


DEST = file(7593, "policy")


def actions(x):
    votes = prior.choose(x["margin"][..., [0, 7]])
    v = prior.functions(votes)
    main = prior.histories(v)
    np.testing.assert_array_equal(main[..., 0], x["paths"][..., 0])
    last = np.empty(main.shape[:-2] + (2, 2), np.int8)
    for a, b in np.ndindex(2, 2):
        last[..., a, b, 0, :] = v[..., a, 6, 0, :]
        last[..., a, b, 1, :] = v[..., b, 2, 0, :]
    return np.moveaxis(np.concatenate([main, last], axis=-2), -1, 1)


def policy(x, z):
    if not np.array_equal(z["mass"], audit.pmf()) or not np.array_equal(
        z["paths"], x["paths"]
    ):
        raise ValueError("Changed audits or decisions")
    return {
        "actions": actions(x),
        "mass": z["mass"],
        "rates": z["rates"],
        "groups": z["groups"],
        "methods": np.array(
            ["unmarked", "first preferred", "last preferred", "first only", "last only"]
        ),
    }


def report():
    x = io.load(prior.DEST, PINS[7584])
    z = io.load(audit.DEST, PINS[7590])
    return {
        "run": 7593,
        "registration": REG,
        "sources": [PINS[7584], PINS[7590]],
        "layout": "Model, shift/full readout, operator, prompt, first and second observed rules, five allowed actions. Hidden truth is not an input.",
    }, policy(x, z)


if __name__ == "__main__":
    io.save(DEST, *report())
