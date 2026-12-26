"""R6687. Select a single predictive prior using only development observations."""

import numpy as np
import rtm_repair_retrust_search as search

io = search.io
PINS = search.PINS
DEST = search.file(6687, "select")


def report():
    u = io.load(search.DEST, PINS[6686])
    np.testing.assert_array_equal(u["config"], search.CONFIG)
    loss = u["nll"]
    if loss.shape != (16, 2, 7, 2, 16) or not np.isfinite(loss).all():
        raise ValueError("Incomplete search")
    score = loss.mean((1, 2, 3, 4))
    i = int(np.argmin(score))
    return {
        "run": 6687,
        "registration": search.REG,
        "sources": [PINS[6686]],
        "layout": "Unweighted mean log loss. The original prior comes first to break ties. No held histories used for selection.",
    }, {
        "score": score,
        "winner": np.asarray(i),
        "setting": u["config"][i],
        "scenario": loss.mean((1, 3, 4)),
        "references": u["controls"].mean((1, 2, 3, 4)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
