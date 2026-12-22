"""R7771. Independent tasks for a learned transformation similarity."""

import numpy as np
import rtm_repair_memonumeric_data as prior
import rtm_repair_memoresidual_data as previous
import rtm_repair_memosymmetry_data as base

io, PINS, MODELS, WORLDS, prompt = (
    prior.io,
    prior.PINS,
    prior.MODELS,
    prior.WORLDS,
    prior.prompt,
)
ROWS = prior.ROWS
REG = "7b3d0a7cdd213b8a7cdddae67a7ba15950a9eef1"
SOURCES = (*previous.SOURCES, 7753)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoeditmap-{label}.json"


DEST = file(7771, "data")


def factories():
    from rtm_repair_memoeditmap_order import factory as first
    from rtm_repair_memoeditmap_other import factory as second

    return (*first(), *second())


layouts = base.layouts
INJECT = np.array([16 * w + i for w in range(4) for i in (0, 3, 4, 9, 10, 15)])


def report():
    import rtm_repair_memoeditmap_feature as features

    joined = prior.prior.prior
    hist = joined.past()
    old = io.load(joined.DEST, PINS[7623])
    aux = io.load(prior.prior.DEST, PINS[7641])
    dev = io.load(prior.DEST, PINS[7656])
    recent = io.load(base.DEST, PINS[7671])
    factor = io.load(previous.previous.previous.previous.previous.DEST, PINS[7686])
    polar = io.load(previous.previous.previous.previous.DEST, PINS[7704])
    last = io.load(previous.previous.previous.DEST, PINS[7719])
    context = io.load(previous.previous.DEST, PINS[7737])
    recent_holdout = io.load(previous.DEST, PINS[7753])
    train = np.stack(
        [
            features.transform(item["runs"])
            for item in (polar, last, context, recent_holdout)
        ]
    )
    history = hist + [
        {"runs": d["runs"].reshape(128, 2, 3)}
        for d in (aux, dev, recent, factor, polar, last, context, recent_holdout)
    ]
    fresh = prior.prior.panel(factories(), history, old)
    if any(
        set(fresh["names"]).intersection(d["names"])
        for d in (aux, dev, recent, factor, polar, last, context, recent_holdout)
    ):
        raise ValueError("Repeated task")
    position = fresh.pop("testPhi")
    split = fresh.pop("oldPhi").shape[-1]
    if split != dev["baseWidth"]:
        raise ValueError("Unexpected channel width")
    return {
        "run": 7771,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Signed transformation evidence fitted on R7704, R7719, R7737 and R7753 only. Observed and unseen inputs for 64 tool pairs and sixteen display orders.",
    }, dict(
        **fresh,
        training=train,
        coef=features.fit(train),
        edit=features.transform(fresh["runs"]),
        **{k: v for k, v in layouts().items() if not k.startswith("train")},
        inject=INJECT,
        general=dev["general"],
        baseWidth=np.array(split),
        oldPhi=position,
        testPhi=prior.extend(fresh["runs"], position),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
