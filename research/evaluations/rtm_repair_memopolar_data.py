"""R7704. Independent tasks for symmetric activation differences."""

import numpy as np
import rtm_repair_memofactor_data as previous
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
REG = "bc538225e77e254de2501a42b94bbe0bba2fc5a7"
SOURCES = (*previous.SOURCES, 7686)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopolar-{label}.json"


DEST = file(7704, "data")


def factories():
    from rtm_repair_memopolar_order import factory as first
    from rtm_repair_memopolar_other import factory as second

    return (*first(), *second())


layouts = base.layouts


def report():
    joined = prior.prior.prior
    hist = joined.past()
    old = io.load(joined.DEST, PINS[7623])
    aux = io.load(prior.prior.DEST, PINS[7641])
    dev = io.load(prior.DEST, PINS[7656])
    recent = io.load(base.DEST, PINS[7671])
    last = io.load(previous.DEST, PINS[7686])
    history = hist + [
        {"runs": d["runs"].reshape(128, 2, 3)} for d in (aux, dev, recent, last)
    ]
    fresh = prior.prior.panel(factories(), history, old)
    if any(
        set(fresh["names"]).intersection(d["names"]) for d in (aux, dev, recent, last)
    ):
        raise ValueError("Repeated task")
    position = fresh.pop("testPhi")
    split = fresh.pop("oldPhi").shape[-1]
    if split != dev["baseWidth"]:
        raise ValueError("Unexpected channel width")
    return {
        "run": 7704,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Frozen R7672/73 readers. Observed and unseen inputs for 64 tool pairs and sixteen display orders.",
    }, dict(
        **fresh,
        **{k: v for k, v in layouts().items() if not k.startswith("train")},
        general=dev["general"],
        baseWidth=np.array(split),
        oldPhi=position,
        testPhi=prior.extend(fresh["runs"], position),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
