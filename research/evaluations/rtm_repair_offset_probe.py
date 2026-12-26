"""R6310. Query the selected operation and freeze predictions before target calls."""

import numpy as np
import rtm_repair_notice_probe as old
import rtm_repair_offset_policy as policy

data = policy.data
io = data.io
PINS = policy.PINS
DEST = data.file(6310, "probe")
FREEZE = "1d1251c51156b175dd98854d03a07e2eaf45f46c"


def report():
    a = io.load(data.DEST, PINS[6304])
    p = io.load(policy.DEST, PINS[6309])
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
    prediction = table[a["family"][:, None, None], p["choice"]]
    return {
        "run": 6310,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[6304], PINS[6309]],
        "referenceCalls": 24,
        "probeCalls": 48,
        "layout": "Memoized counterfactual replies per tool, chosen operation and current settings. Each decision uses one selected reply. Prediction appends prior and current settings and two predicted states to the policy axes.",
    }, {
        "book": book,
        "receipts": np.array(receipts).reshape(6, 2, 4, 2),
        "prediction": prediction,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
