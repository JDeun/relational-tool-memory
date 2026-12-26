"""R7981. Unseen panel for individual-write suppression, no test adaptation."""

import numpy as np
import rtm_repair_memotransfercheck_data as base

io, PINS, MODELS, TRUST = base.io, base.PINS, base.MODELS, base.TRUST
REG = "846e036aec293b3ea2284b1b16902b0bd012d446"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memogatehold-{label}.json"


DEST = file(7981, "data")


def report():
    import rtm_repair_memocalc_data as calc
    import rtm_repair_memofield_data as field
    import rtm_repair_memogatehold_first as first
    import rtm_repair_memogatehold_second as second
    import rtm_repair_memogatelearn_policy as gate
    import rtm_repair_memomasknum_data as mask
    import rtm_repair_memopersist_data as prior
    import rtm_repair_memopick_data as pick
    import rtm_repair_memoprecise_data as numeric
    import rtm_repair_memorevise_data as rev

    training = io.load(base.baseline.DEST, PINS[7945])
    panels = (
        (7804, field),
        (7822, calc),
        (7840, pick),
        (7858, rev),
        (7882, numeric),
        (7900, mask),
        (7930, prior),
        (7966, base),
    )
    previous = [(n, io.load(module.DEST, PINS[n])) for n, module in panels]
    d = base.build(
        (*first.pairs(), *second.pairs()),
        (*first.FIELDS, *second.FIELDS),
        previous,
        training,
    )
    old = previous[-1][1]
    if set(old["testText"].flat).intersection(d["testText"].flat):
        raise ValueError("Gate development overlap")
    gate_weights = io.load(gate.DEST, PINS[7978])["weights"]
    if gate_weights.shape != (3, 3, 2, 14) or not np.isfinite(gate_weights).all():
        raise ValueError("Incorrect frozen gate")
    return {
        "run": 7981,
        "registration": REG,
        "sources": [PINS[n] for n in [*(n for n, _ in panels), 7945, 7978]],
        "layout": "Eight earlier panels excluded. Frozen ridge and individual gate coefficients. No selected-slot labels or learned decisions from development. Train arrays are for ridge integrity checks only.",
    }, {**d, "coef": old["coef"], "gateWeights": gate_weights}


if __name__ == "__main__":
    io.save(DEST, *report())
