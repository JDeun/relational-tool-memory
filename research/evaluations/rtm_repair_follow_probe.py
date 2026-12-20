"""R6338. Execute and decode counterfactual replies after priority lock."""

import numpy as np
import rtm_repair_follow_priority as priority
import rtm_repair_notice_probe as old

policy = priority.policy
data = policy.data
io = data.io
PINS = policy.PINS
DEST = data.file(6338, "probe")
FREEZE = "dc5a103dea9251cd64daadbfd741bceaf00d08a5"


def report():
    a = io.load(data.DEST, PINS[6328])
    z = io.load(priority.ex.DEST, PINS[6334])
    p = io.load(priority.DEST, PINS[6337])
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
    both = np.empty_like(table)
    for f, j, k in np.ndindex(6, 2, 4):
        first = data.tools.call(f, j, int(cases[k, j]), "probe")
        second = data.tools.call(f, 1 - j, int(cases[k, 1 - j]), "probe")
        receipts.append((first, second))
        for i, prior in enumerate(cases):
            state = old.decode(prior, j, first, book[f, j])
            table[f, j, i, k] = state
            both[f, j, i, k] = old.decode(state, 1 - j, second, book[f, 1 - j])
    r, _, _, previous = z["testRows"].transpose(2, 0, 1)
    family = a["family"][r]
    pred = table[family, p["choice"], previous]
    full = both[family, p["choice"], previous]
    changed = (pred != cases[previous][..., None, :]).any(-1)
    if not np.all(full == cases) or not np.all(
        changed
        == np.take_along_axis(
            (cases[previous][..., None, :] != cases)[None, None, None],
            p["choice"][..., None, None],
            -1,
        )[..., 0]
    ):
        raise ValueError("Observation mismatch")
    return {
        "run": 6338,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[k] for k in (6328, 6334, 6337)],
        "referenceCalls": 24,
        "probeCalls": 96,
        "layout": "Paired counterfactual outputs for each family, first selection and current setting. One receipt exposed per row, second only for the selected row. Prediction adds current settings and predicted bits. The old settings are sampled in R6334.",
    }, {
        "book": book,
        "receipts": np.array(receipts).reshape(6, 2, 4, 2, 2),
        "prediction": pred,
        "full": full,
        "reply": changed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
