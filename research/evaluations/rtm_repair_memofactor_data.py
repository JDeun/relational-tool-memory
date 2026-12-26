"""R7686. Unseen pairs with a frozen reference and a learned interaction."""

import numpy as np
import rtm_repair_memonumeric_data as prior
import rtm_repair_memosymmetry_data as base

io, PINS, MODELS, WORLDS, prompt = (
    prior.io,
    prior.PINS,
    prior.MODELS,
    prior.WORLDS,
    prior.prompt,
)
ROWS = prior.ROWS
REG = "e4cd95c09b44b7ebd398948fc2b648b00af86367"
SOURCES = (*base.SOURCES, 7671)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofactor-{label}.json"


DEST = file(7686, "data")


def factories():
    from rtm_repair_memofactor_order import factory as first
    from rtm_repair_memofactor_other import factory as second

    return (*first(), *second())


layouts = base.layouts


def report():
    joined = prior.prior.prior
    hist = joined.past()
    old = io.load(joined.DEST, PINS[7623])
    aux = io.load(prior.prior.DEST, PINS[7641])
    dev = io.load(prior.DEST, PINS[7656])
    recent = io.load(base.DEST, PINS[7671])
    history = hist + [
        {"runs": d["runs"].reshape(128, 2, 3)} for d in (aux, dev, recent)
    ]
    fresh = prior.prior.panel(factories(), history, old)
    if any(set(fresh["names"]).intersection(d["names"]) for d in (aux, dev, recent)):
        raise ValueError("Repeated task")
    position = fresh.pop("testPhi")
    split = fresh.pop("oldPhi").shape[-1]
    if split != dev["baseWidth"]:
        raise ValueError("Unexpected channel width")
    np.testing.assert_array_equal(recent["trainPhi"], dev["testPhi"])
    np.testing.assert_array_equal(recent["trainBatches"], layouts()["trainBatches"])
    return {
        "run": 7686,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Train on R7656, test 16 fresh groups. Batches 0 to 3 each contain all four option orientations in each group of four. The fifth legacy batch is excluded.",
    }, dict(
        **fresh,
        **layouts(),
        general=dev["general"],
        train=dev["runs"],
        baseWidth=np.array(split),
        oldPhi=position,
        testPhi=prior.extend(fresh["runs"], position),
        trainPhi=dev["testPhi"],
    )


if __name__ == "__main__":
    io.save(DEST, *report())
