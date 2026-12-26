"""R6120. Three archived test sets with the same eight pre-inspection readers."""

import numpy as np
import rtm_repair_select_data as data

PINS = data.PINS
io = data.io
REG = "bb7f15484b827d30009b923dd5e22929b21b9539"
DEST = data.file(6120, "oracle-data")
ARMS = (
    "joint",
    "episodeOnly",
    "relationOnly",
    "off",
    "lexical",
    "projection",
    "logistic",
    "outside",
)
COHORTS = (
    (6084, "plan", data.base),
    (6099, "source-plan", data.older),
    (6113, "select-plan", data),
)


def report():
    import json

    names = []
    order = []
    prob = []
    site = []
    for n, tag, mod in COHORTS:
        path = data.file(n, tag)
        meta = json.loads(path.read_text())
        if tuple(meta["arms"][:8]) != ARMS:
            raise ValueError("Reader order")
        raw = io.load(path, PINS[n])
        names.append([[a[0] for a in pair] for pair in mod.tools()[-12:]])
        order.append(mod.schedule()[-12:])
        prob.append(raw["prob"][:, :8])
        site.append(raw["buy"][:, 3])
    if np.unique(names).size != 72:
        raise ValueError("Overlapping test names")
    order = np.stack(order)
    return {
        "run": 6120,
        "registration": REG,
        "sources": [PINS[n] for n in (6084, 6099, 6113)],
        "arms": ARMS,
        "layout": "Original, fresh, selective cohorts. Frozen predictions only, one copy per held query, original eight readers. Label-dependent oracle analysis.",
    }, {
        "names": np.array(names),
        "target": order < 2,
        "far": order % 2 == 1,
        "prob": np.stack(prob),
        "site": np.stack(site),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
