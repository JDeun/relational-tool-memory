"""R7930. New fields and arithmetic tools for frozen trust routing."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "12d65f2684c937b905b7610635e93de69dab2879"
MODELS = ("qwen", "gemma")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopersist-{label}.json"


DEST = file(7930, "data")
FIELDS = (
    "papermaking",
    "stargazing",
    "seeds",
    "aquariums",
    "camping",
    "restoration",
    "dance",
    "beekeeping",
    "embroidery",
    "theaters",
    "ice sculpture",
    "screenprinting",
    "aqueducts",
    "kites",
    "cheese",
    "lighthouses",
)


def check_fresh(runs, previous):
    keys = set(runs[..., 0].flat)
    if len(keys) != 192:
        raise ValueError("Duplicate inputs in new panel")
    for n, x in previous:
        overlap = keys.intersection(x[..., 0].flat)
        if overlap:
            raise ValueError(f"Reused input from R{n}: {sorted(overlap)}")


def report():
    import rtm_repair_memocalc_data as calc
    import rtm_repair_memofield_data as field
    import rtm_repair_memomasknum_data as mask
    import rtm_repair_memoparallel_data as train
    import rtm_repair_memopersist_first as first
    import rtm_repair_memopersist_second as second
    import rtm_repair_memopick_data as pick
    import rtm_repair_memoprecise_data as numeric
    import rtm_repair_memorevise_data as rev

    # Reuse all checks on collision positions, relative signs and expected arithmetic.
    d = mask.capture((*first.pairs(), *second.pairs()))
    d["groups"] = np.repeat(FIELDS, 4)
    panels = (
        (7804, field),
        (7822, calc),
        (7840, pick),
        (7858, rev),
        (7882, numeric),
        (7900, mask),
    )
    check_fresh(
        d["runs"], ((n, io.load(mod.DEST, PINS[n])["runs"]) for n, mod in panels)
    )
    src = io.load(train.DEST, PINS[7918])
    t = numeric.materialize(d["runs"])
    for kind in ("test", "repaired", "repairedCheck"):
        d[kind + "Key"] = t[kind + "Key"][..., :19].copy()
        d[kind + "Text"] = t[kind + "Text"]
    for key in ("trainKey", "trainMass", "trainTrust", "general", "profiles"):
        d[key] = src[key]
    if set(d["testText"].flat).intersection(src["trainText"]):
        raise ValueError("Training overlap")
    if set(d["testText"].flat).intersection(src["testText"].flat):
        raise ValueError("Development overlap")
    np.testing.assert_array_equal(d["repairedCheckText"], d["repairedText"])
    np.testing.assert_array_equal(d["repairedCheckKey"], d["repairedKey"])
    return {
        "run": 7930,
        "registration": REG,
        "sources": [PINS[n] for n in [*(n for n, _ in panels), 7918]],
        "layout": "Independent tools, 16 fields by four tools. Frozen R7918 training arrays for ridge verification only. General controls repeated.",
    }, d


if __name__ == "__main__":
    io.save(DEST, *report())
