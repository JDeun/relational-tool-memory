"""R7671. Unseen pairs with balanced display groups for symmetry training."""

import numpy as np
import rtm_repair_memonumeric_data as prior

io, PINS, MODELS, WORLDS, prompt = (
    prior.io,
    prior.PINS,
    prior.MODELS,
    prior.WORLDS,
    prior.prompt,
)
ROWS = prior.ROWS
REG = "6ed597d8413a73e33c8fcd94b8b2af9149b56a7a"
SOURCES = (*prior.SOURCES, 7656)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memosymmetry-{label}.json"


DEST = file(7671, "data")


def factories():
    from rtm_repair_memosymmetry_order import factory as first
    from rtm_repair_memosymmetry_other import factory as second

    return (*first(), *second())


def layouts():
    d = prior.layouts()
    i, lang, lf, rf, rev = ROWS.T
    # Train on each language and answer order over a four-update cycle.
    rotating = np.stack(
        [np.flatnonzero((i + phase) % 4 == 2 * lang + rev) for phase in range(4)]
    )
    fixed = np.flatnonzero((lf == i % 2) & (rf == (i // 2) % 2))
    np.testing.assert_array_equal(ROWS[fixed], d["trainRows"])
    np.testing.assert_array_equal(np.sort(rotating.ravel()), np.arange(len(ROWS)))
    indices = np.vstack([rotating, fixed[None]])
    groups = (indices[:, None, :] + len(ROWS) * np.arange(4)[None, :, None]).reshape(
        5, 1024
    )
    return dict(d, trainRows=ROWS, trainBatches=groups)


def report():
    joined = prior.prior.prior
    hist = joined.past()
    old = io.load(joined.DEST, PINS[7623])
    aux = io.load(prior.prior.DEST, PINS[7641])
    dev = io.load(prior.DEST, PINS[7656])
    history = hist + [{"runs": d["runs"].reshape(128, 2, 3)} for d in (aux, dev)]
    fresh = prior.prior.panel(factories(), history, old)
    if any(set(fresh["names"]).intersection(d["names"]) for d in (aux, dev)):
        raise ValueError("Repeated task")
    position = fresh.pop("testPhi")
    split = fresh.pop("oldPhi").shape[-1]
    if split != dev["baseWidth"]:
        raise ValueError("Unexpected channel width")
    return {
        "run": 7671,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Train on R7656, test 16 fresh groups. Batches 0 to 3 each contain all four option orientations in each group of four. Batch 4 repeats the fixed-option control.",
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
