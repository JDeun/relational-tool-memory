"""R8029. Change just one demonstration digit without changing any policy event."""

import numpy as np
import rtm_repair_memolane_data as source

io, PINS, MODELS, ARMS = source.io, source.PINS, source.MODELS, source.ARMS
REG = "89b2165bc7b4aebd014a4acde2db41569abaadbf"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolaneexample-{label}.json"


DEST = file(8029, "data")


def modify(s):
    marker = '"value":1}}}'
    if s.count(marker) != 1:
        raise ValueError("Expected exactly one example amount")
    return s.replace(marker, '"value":2}}}')


def report():
    d = io.load(source.DEST, PINS[8023])
    text = np.array([[modify(str(s)) for s in row] for row in d["right"]])
    if (d["request"] <= 2).any() or (d["cap"] <= 2).any():
        raise ValueError("Example could be a target")
    return {
        "run": 8029,
        "registration": REG,
        "sources": [PINS[8023]],
        "layout": "Copy R8023 with only the JSON example amount changed from one to two. No change to any prefix through the checked record.",
    }, {**d, "right": text}


if __name__ == "__main__":
    io.save(DEST, *report())
