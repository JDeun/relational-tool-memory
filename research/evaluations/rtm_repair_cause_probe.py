"""R6372. Query the selected operation and freeze predictions before target calls."""

import numpy as np
import rtm_repair_cause_policy as policy
import rtm_repair_notice_probe as old

data = policy.data
io = data.io
PINS = policy.PINS
DEST = data.file(6372, "probe")
FREEZE = "1ae379f0202378d3428794fd6030df1fb7b4ffdf"


def report():
    a = io.load(data.DEST, PINS[6364])
    p = io.load(policy.DEST, PINS[6371])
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
    obs = io.load(policy.observe.DEST, PINS[6368])
    example = obs["receipt"][0, ::256, :, 0]
    if (example == book[:, :, 0, 0]).any():
        raise ValueError("Repeated experimental input")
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
        "run": 6372,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[6364], PINS[6368], PINS[6371]],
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
