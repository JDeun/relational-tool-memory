"""R8223. Independently reconstruct pre-query decisions and budgeted paired estimates."""

import numpy as np
import rtm_repair_memobudgetask_policy as p
from rtm_repair_memobudgetask_check import check
from rtm_repair_memobudgetask_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8223, "verify")


def report():
    d = io.load(p.p.DEST, PINS[8215])
    original = io.load(p.p.file(8218, "policy"), PINS[8218])
    z = io.load(p.p.file(8219, "score"), PINS[8219])
    h = io.load(p.DEST, PINS[8221])
    score = io.load(p.file(8222, "score"), PINS[8222])
    for j, name in enumerate(p.p.MODELS):
        x = io.load(p.p.file(j + 8216, name), PINS[j + 8216])
        independent = replay(d, x, original, j)
        np.testing.assert_allclose(
            h["rank"][j], independent["rank"], rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(h["table"][j], independent["table"])
        for k, col in enumerate(h["rank"][j].T):
            picked = sorted(range(128), key=lambda i: -col[i])[:32]
            np.testing.assert_array_equal(
                np.isin(np.arange(128), picked), score["chosen"][j, k]
            )
        np.testing.assert_array_equal(score["chosen"][j, 3], 0.25)
        for i in range(128):
            wrong = h["table"][j, i] != z["target"][i, :, None]
            np.testing.assert_array_equal(
                score["branchPerfect"][j, i], ~wrong[:, z["keep"][j, i]].any(1)
            )
    return {
        "run": 8223,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8215, 8216, 8217, 8218, 8219, 8221, 8222)],
        "layout": "Independent priorities, branches, budget allocation and exact diagnostic reliability expectation.",
    }, check(
        h["rank"], h["table"], z["reply"], z["target"], z["keep"], z["group"], score
    )


if __name__ == "__main__":
    io.save(DEST, *report())
