"""R5993. Independent role and update phrases in two fixed sets of 24."""

import numpy as np
import rtm_clause_text as old
import rtm_target_negated as neg
import rtm_target_plain as plain

REG = "c2219afcbacf9f98bcc009c625e89ef90309f9b3"
io = old.io
DEST = old.data.file(5993, "target-text")


def order():
    return np.random.default_rng(599301).permutation(192)


def report():
    rows = np.array([plain.PAIRS, neg.PAIRS])
    if (
        rows.shape != (2, 24, 4)
        or len(set(rows.flat)) != 192
        or np.intersect1d(old.clauses(), rows).size
    ):
        raise ValueError("Need 48 fresh situations")
    for i in (0, 1):
        for verb in rows[i, :, 2:].flat:
            if ("not" in verb.split()) != bool(i):
                raise ValueError("Polarity mismatch")
    records = [
        f"Component: {x}\nRole:" if j < 2 else f"Update: {x}\nStatus:"
        for row in rows.reshape(-1, 4)
        for j, x in enumerate(row)
    ]
    return {
        "run": 5993,
        "registration": REG,
        "axes": "Shuffled role or event phrases, no evaluation key.",
    }, {"records": np.array(records)[order()]}


if __name__ == "__main__":
    io.save(DEST, *report())
