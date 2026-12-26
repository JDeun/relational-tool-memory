"""R8002. Unseen panel for relation-specific rechecks, no test adaptation."""

import numpy as np
import rtm_repair_memotransfercheck_data as base

io, PINS, MODELS, TRUST = base.io, base.PINS, base.MODELS, base.TRUST
REG = "d52b223992a20e0522767d6a7e59000c44f199d5"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memowitnesshold-{label}.json"


DEST = file(8002, "data")


def report():
    import rtm_repair_memocalc_data as calc
    import rtm_repair_memofield_data as field
    import rtm_repair_memogatehold_data as past
    import rtm_repair_memomasknum_data as mask
    import rtm_repair_memopersist_data as prior
    import rtm_repair_memopick_data as pick
    import rtm_repair_memoprecise_data as numeric
    import rtm_repair_memorevise_data as rev
    import rtm_repair_memowitness_first as first
    import rtm_repair_memowitness_second as second
    from rtm_repair_memofixedmix_data import flips
    from rtm_repair_memowitness_check import verify
    from rtm_repair_memowitness_policy import compare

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
        (7981, past),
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
    w = compare(d["runs"])
    verify(d["runs"], w)
    rows = np.arange(1024).reshape(16, 4, 16)[np.arange(16), np.arange(16) % 4].ravel()
    coef = io.load(base.baseline.file(7948, "policy"), PINS[7948])["coef"]
    np.testing.assert_array_equal(coef, old["coef"])
    return {
        "run": 8002,
        "registration": REG,
        "sources": [PINS[n] for n in [*(n for n, _ in panels), 7945, 7948]],
        "layout": "Nine prior panels excluded. Both displays and orders. Fixed individual and joint expression competition and live subset of 16 tools.",
    }, {**d, "coef": coef, "flip": flips(64), "rows": rows, "witness": w}


if __name__ == "__main__":
    io.save(DEST, *report())
