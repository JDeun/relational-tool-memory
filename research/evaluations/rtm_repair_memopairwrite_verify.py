"""R8127. Check actions against raw logits and public records, then reconstruct gates."""

import numpy as np
import rtm_repair_memopairwrite_data as p
from rtm_repair_memopairwrite_check import check
from rtm_repair_memopairwrite_raw import actions

io, PINS = p.io, p.PINS
DEST = p.file(8127, "verify")


def gates(counts, interval, restored, general):
    hard = counts[:, 1]
    lower = interval[:, :, 0]
    improved = (
        (hard[:, 0] >= 20)
        & (hard[:, 0] >= hard[:, 1:3].max(1) + 3)
        & (lower[:, :2].min(1) > 0)
        & (counts[:, 0, 0] + 2 >= counts[:, 0, 1])
        & restored
        & general
    )
    unique = (
        improved
        & (hard[:, 0] >= np.maximum(hard[:, 3], hard[:, 8:].max(1)) + 2)
        & (lower[:, 2:].min(1) > 0)
        & (hard[:, 0] > hard[:, 4:6].max(1))
    )
    return improved, unique


def report():
    eq = np.testing.assert_array_equal
    d = io.load(p.DEST, PINS[8122])
    y = io.load(p.file(8125, "policy"), PINS[8125])
    z = io.load(p.file(8126, "score"), PINS[8126])
    actual = []
    for m, name in enumerate(p.MODELS):
        x = io.load(p.file(8123 + m, name), PINS[8123 + m])
        eq(x["keys"], d["keys"])
        eq(
            y["restored"][m],
            np.array_equal(x["amountLogits"][:, 0], x["amountLogits"][:, -1]),
        )
        eq(y["general"][m], np.count_nonzero(x["generalMax"]) == 0)
        actual.append(actions(x, d["keys"], d["train"], y["directMargin"][m]))
    eq(y["amount"], np.stack(actual))
    # Independently recover the supervised labels from R436 permission rows.
    lane = d["keys"][512:1024:16, 3]
    allowed = d["allowed"][np.arange(32), :, :, lane, :]
    eq((allowed * np.arange(1, 9)).max(-1), d["target"])
    result = check(y["amount"], d["keys"], d["match"], z)
    improved, internal = gates(
        result["counts"], result["interval"], y["restored"], y["general"]
    )
    eq(z["improved"], improved)
    eq(z["internal"], internal)
    return {
        "run": 8127,
        "registration": p.REG,
        "sources": [PINS[i] for i in range(8122, 8127)],
        "layout": "Raw arm logits, reconstructed public direct features, least squares refits, R436 approvals, change and language splits, clustered confidence intervals and both gates.",
    }, dict(**result, improved=improved, internal=internal)


if __name__ == "__main__":
    io.save(DEST, *report())
