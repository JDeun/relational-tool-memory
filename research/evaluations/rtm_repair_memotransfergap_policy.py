"""R7975. Lock a post-hoc contrast of paired internal and direct ablations."""

import numpy as np
import rtm_repair_memotransfercheck_policy as panel

src, io, PINS = panel.src, panel.io, panel.PINS
REG = "af329156cc248620afe484ed873713a85444e88e"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotransfergap-{label}.json"


DEST = file(7975, "policy")
CONDITIONS = ("skip", "random exact", "learned exact", "learned noisy with acceptance")
ELEMENTS = ("neutral", "drop old", "drop recent", "drop joint")


def pairs(methods):
    if len(set(methods)) != len(methods):
        raise ValueError("Ambiguous method names")
    return np.array(
        [
            [
                methods.index("internal"),
                methods.index("internal neutral" if j == 0 else name),
                methods.index("ridge"),
                methods.index("ridge " + name),
            ]
            for j, name in enumerate(ELEMENTS)
        ],
        dtype=np.int64,
    )


def report():
    import json

    info = json.loads(panel.DEST.read_text())
    if io.sha(panel.DEST) != PINS[7969] or tuple(info["methods"]) != panel.METHODS:
        raise ValueError("Altered methods")
    return {
        "run": 7975,
        "registration": REG,
        "sources": [PINS[7969]],
        "conditions": CONDITIONS,
        "elements": ELEMENTS,
        "layout": "Post-hoc paired removal. Four rows, each with internal full and ablated, direct full and ablated. Allocation and acceptance held fixed for both readers.",
    }, {"pairs": pairs(panel.METHODS)}


if __name__ == "__main__":
    io.save(DEST, *report())
