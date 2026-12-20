"""R6317. Obtain the joint law from stored, independently executed tool calls."""

import numpy as np
import rtm_repair_fifth_policy as policy
import rtm_repair_offset_score as old

io = policy.io
PINS = policy.PINS
DEST = policy.file(6317, "world")


def events(cases, book, receipts, target):
    # Record changes by matching the actual reply against prior settings.
    # Verify the second check uniquely identifies the remaining result.
    observed = np.empty((6, 2, 4, 4), bool)
    failed = np.empty_like(observed)
    for f, j, b, k in np.ndindex(6, 2, 4, 4):

        def decode(op, f=f, k=k):
            match = np.all(book[f, op] == receipts[f, op, k], axis=-1)
            if match.sum() != 1:
                raise ValueError("Unknown probe")
            return match.argmax()

        first = decode(j)
        second = decode(1 - j)
        observed[f, j, b, k] = first != cases[b, j]
        old_output = target[f, 1 - j, cases[b, 1 - j], 1]
        actual = target[f, 1 - j, cases[k, 1 - j], 1]
        failed[f, j, b, k] = old_output != actual
        if target[f, 1 - j, second, 1] != actual or first != cases[k, j]:
            raise ValueError("Insufficient follow-up")
    dist = np.zeros((6, 2, 2, 2, 2))
    different = cases[:, None] != cases[None, :]
    for f, j, high in np.ndindex(6, 2, 2):
        rates = np.where(np.arange(2) == (j if high else 1 - j), 0.5, 0.125)
        prob = 0.25 * np.where(different, rates, 1 - rates).prod(-1)
        np.add.at(
            dist[f, j, high],
            (observed[f, j].astype(int), failed[f, j].astype(int)),
            prob,
        )
    np.testing.assert_array_equal(dist, np.broadcast_to(dist[0, 0], dist.shape))
    return dist


def report():
    a = io.load(old.data.DEST, PINS[6304])
    z = io.load(old.probe.DEST, PINS[6310])
    y = io.load(old.DEST, PINS[6311])
    dist = events(a["cases"], z["book"], z["receipts"], y["target"])
    high = y["topic"][:, None, None] ^ a["cases"][None, :, ::-1]
    return {
        "run": 6317,
        "registration": policy.REG,
        "sources": [PINS[k] for k in (6304, 6310, 6311)],
        "layout": "Event distribution by family, inspected operation, inspected was higher risk, observed change and remaining error. High-risk operation by report, linkage and winner. Only the evaluator sees this table.",
    }, {"events": dist, "high": high, "law": y["law"]}


if __name__ == "__main__":
    io.save(DEST, *report())
