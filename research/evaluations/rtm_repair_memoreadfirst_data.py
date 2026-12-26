"""R8305. New crossed directives and a second untouched state from the prior task."""

import numpy as np
import rtm_repair_memobindroles_data as old

io, PINS, MODELS, p = old.io, old.PINS, old.MODELS, old.p
REG = "bb402642e0a2d7795ed258219f4462f0f35618d9"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoreadfirst-{label}.json"


DEST = file(8305, "data")


def report():
    from rtm_repair_memoreadfirst_text import NOVEL

    table = np.array(NOVEL)
    old.validate(table, 12)
    earlier = io.load(old.DEST, PINS[8293])

    def clauses(seq):
        return {old.words(c) for s in seq for c in s.split(". ")}

    if any(
        clauses(table.flat) & clauses(earlier[part + "Text"])
        for part in ("train", "test")
    ):
        raise ValueError("Repeated clause")
    source = io.load(p.old.old.DEST, PINS[8167])
    idx, _ = p.pairs(source)
    group = 8 * source["group"][idx] + source["kind"][idx]
    ix, labels, text = old.plan(table, group, 830501)
    # Both paths start at every presentation. Neither the schedule nor the
    # hidden test label is passed to the gate, which sees current tokens only.
    key = 4 * ix + 2 * (labels[:, 0] > 0) + (labels[:, 1] > 0)
    mate = key.argsort()[key ^ 1]
    np.testing.assert_array_equal(ix[mate], ix)
    np.testing.assert_array_equal(mate[mate], np.arange(512))
    return {
        "run": 8305,
        "registration": REG,
        "seed": 830501,
        "sources": [PINS[8167], PINS[8293]],
        "layout": "Shuffled presentations, opposite directive pointer, no test labels. Replay each A-B-A path by schedule.",
    }, {"testIndex": ix, "testText": text, "mate": mate}


if __name__ == "__main__":
    io.save(DEST, *report())
