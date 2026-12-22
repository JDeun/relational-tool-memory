"""R7542. Freeze an agreement-based decision to abstain from repeat calls."""

import numpy as np
import rtm_repair_memofeedback_data as src
from rtm_repair_memofeedback_policy import METHODS, STATES, choose
from rtm_repair_memorepeat_policy import RATES, history

io, PINS = src.io, src.PINS
REG = "1f1d50d925c76d8b4e475310e713da9023c21024"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoskip-{label}.json"


DEST = file(7542, "policy")


def rerun():
    # These fixture factories receive all three sets of arguments. They only
    # execute the two historical inputs for the counterfactual response table.
    import rtm_repair_memofeedback_order as order
    import rtm_repair_memofeedback_other as other

    def first(names, functions, past, probe, query):
        return history(functions, past, probe)

    def second(left, right, past, probe, query):
        return history((left[1], right[1]), past, probe)

    return np.asarray(order.build(first) + other.build(second))


def actions(x):
    margin = x["margin"]
    if (
        margin.shape != (2, 32, 2, 2, 2, 2, 2, 7, 9)
        or not np.isfinite(margin).all()
        or not np.array_equal(choose(margin), x["paths"])
        or not np.array_equal(x["methods"], METHODS)
        or not np.array_equal(x["states"], STATES)
    ):
        raise ValueError("Changed methods")
    v = margin.reshape(2, 32, 2, 4, 2, 2, 7, 9)[:, :, :, [0, 3], :, :, :, :7]
    v = v.reshape(2, 32, 8, 2, 7, 7).transpose(0, 5, 1, 2, 3, 4)
    joint = np.empty((2, 7, 32, 8, 2, 2), np.int8)
    for a, b in np.ndindex(2, 2):
        value = choose(v[..., a, 0 if a == b else 4])
        second = choose(v[..., 1 - a, 5 if a == b else 1])
        if not np.array_equal(value, second):
            raise ValueError("Truth-dependent reading")
        joint[..., a, b] = value
    p = v[..., 6][..., :, None]
    q = v[..., 2][..., None, :]
    repeat = choose(p) * choose(q) != 1
    past = 0.5 + 0.5 * choose(abs(p) - abs(q))
    return {
        "joint": joint,
        "past": past,
        "repeat": repeat,
        "single": np.broadcast_to(choose(q), joint.shape),
        "rates": RATES,
        "readers": np.array(METHODS[:7]),
    }


def report():
    d = io.load(src.DEST, PINS[7536])
    table = rerun()
    if not np.array_equal(table, d["runs"][:, :2]):
        raise ValueError("Mismatched actual responses")
    x = io.load(src.file(7539, "policy"), PINS[7539])
    return {
        "run": 7542,
        "registration": REG,
        "sources": [PINS[7536], PINS[7539]],
        "layout": "Model, reader, item, language/mapping/receipt group, observed past, observed first check. The chooser has no access to the truth, error bits or reply to a new query.",
    }, {**actions(x), "rerun": table}


if __name__ == "__main__":
    io.save(DEST, *report())
