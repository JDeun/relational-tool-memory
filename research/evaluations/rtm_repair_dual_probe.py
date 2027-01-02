"""R6353. Query the selected operation and freeze predictions before target calls."""

import numpy as np
import rtm_repair_dual_policy as policy
import rtm_repair_notice_probe as old

data = policy.data
io = data.io
PINS = policy.PINS
DEST = data.file(6353, "probe")
FREEZE = "8f1d57757b9b45dcd39ba5e676e480ee5e15fb3f"


def report():
    a = io.load(data.DEST, PINS[6347])
    p = io.load(policy.DEST, PINS[6352])
    cases = a["cases"]
    book = np.array(
        [data.tools.call(f, j, t, "probe") for f, j, t in np.ndindex(6, 2, 2)]
    ).reshape(6, 2, 2, 2)
    if (
        (a["book"][..., 0] == book[..., 0]).any()
        or (book[:, :, 0, 0] != book[:, :, 1, 0]).any()
        or (book[:, :, 0, 1] == book[:, :, 1, 1]).any()
    ):
        raise ValueError("Ambiguous or repeated probe")
    receipts = []
    table = np.empty((6, 2, 4, 4, 2), np.int8)
    for f, j, k in np.ndindex(6, 2, 4):
        answer = data.tools.call(f, j, int(cases[k, j]), "probe")
        receipts.append(answer)
        for i, prior in enumerate(cases):
            table[f, j, i, k] = old.decode(prior, j, answer, book[f, j])
    choice = p["choice"]
    if not np.isin(choice, (0, 1)).all():
        raise ValueError("Invalid choice")
    return {
        "run": 6353,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[6347], PINS[6352]],
        "referenceCalls": 24,
        "probeCalls": 48,
        "layout": "Memoized counterfactual replies per tool, chosen operation and current settings. Each decision uses one selected reply. The policy is pinned by its file hash. Stored predictions by family, selection, old and current setting and two predicted states.",
    }, {
        "book": book,
        "receipts": np.array(receipts).reshape(6, 2, 4, 2),
        "prediction": table,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
