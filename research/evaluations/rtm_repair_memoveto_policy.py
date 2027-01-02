"""R7578. Apply a historical source sign only on strict vote conflict."""

import numpy as np
import rtm_repair_memoaudit_policy as old

io, PINS = old.io, old.PINS
REG = "d3c87d2bd138a8733e9109c87b32af3c77d6d8be"
METHODS = (
    "veto",
    "old learned",
    "hard",
    "learned on conflict",
    "hidden",
    "direct on conflict",
    "cosine on conflict",
    "opposite",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoveto-{label}.json"


DEST = file(7578, "policy")


def actions(x):
    v = x["paths"]
    if (
        not np.array_equal(x["methods"], old.METHODS)
        or not np.array_equal(x["rates"], old.RATES)
        or v.shape != (2, 32, 8, 2, 2, 3, 8)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
        or not np.array_equal(x["groups"], np.arange(32).reshape(4, 8).T)
    ):
        raise ValueError("Changed inputs")

    def switch(hard, empty, mode):
        opposed = v[..., 1, hard] * v[..., 2, hard] == -1
        use = opposed[..., None] & np.array([False, True, True])
        return np.where(use, v[..., mode], v[..., 0, empty, None])

    internal = switch(5, 0, 5)
    direct = switch(7, 3, 7)
    cosine = switch(6, 6, 6)
    learned = switch(5, 0, 0)
    opposite = v[..., 0][..., [0, 2, 1]]
    methods = np.stack(
        [
            internal,
            v[..., 0],
            v[..., 5],
            learned,
            v[..., 4],
            direct,
            cosine,
            internal[..., [0, 2, 1]],
        ],
        -1,
    )
    return {
        "paths": methods,
        "opposite": opposite,
        "groups": x["groups"],
        "rates": x["rates"],
        "methods": np.asarray(METHODS),
    }


def report():
    return {
        "run": 7578,
        "registration": REG,
        "sources": [PINS[7572]],
        "layout": "R7572 identical axes, with sign reversed at the decision only. A zero vote never triggers a veto.",
    }, actions(io.load(old.DEST, PINS[7572]))


if __name__ == "__main__":
    io.save(DEST, *report())
