"""R5976. Cross entity order with event order, then blind both lists."""

import numpy as np
import rtm_clause_examples as dev
import rtm_clause_holdout as test
import rtm_prefix_transfer_data as data

io = data.io
REG = "a2dd8f0b647d2a5a259e57beb8021f323b6f3023"
DEST = data.file(5976, "clause-text")


def order():
    rng = np.random.default_rng(597601)
    return rng.permutation(384), rng.permutation(192)


def clauses():
    rows = np.array((*dev.TRAIN, *dev.CALIBRATION, *test.PAIRS))
    if tuple(map(len, (dev.TRAIN, dev.CALIBRATION, test.PAIRS))) != (
        16,
        8,
        24,
    ) or rows.shape != (48, 4):
        raise ValueError("Expected disjoint development, calibration and test rows")
    if len(set(rows.ravel())) != 192:
        raise ValueError("Repeated phrase")
    return rows


def report():
    rows = clauses()
    choices = ("sender", "receiver")
    prompts, records = [], []
    for row in rows:
        for i in (0, 1):
            for j in (0, 1):
                phrase = f"{row[i]} {row[2 + j]}; {row[1 - i]} {row[3 - j]}."
                for k in (0, 1):
                    prompts.append(
                        f"Release: {phrase}\nWhich endpoint changed?\nA. {choices[k]}\nB. {choices[1 - k]}\nAnswer:"
                    )
        for i, x in enumerate(row):
            records.append(
                f"Component: {x}\nRole:" if i < 2 else f"Update: {x}\nStatus:"
            )
    if len(set(prompts)) != 384 or len(set(records)) != 192:
        raise ValueError("Repeated display")
    a, b = order()
    return {
        "run": 5976,
        "registration": REG,
        "axes": "Shuffled unlabelled notices with two option orders and isolated role and update records.",
    }, {"prompts": np.array(prompts)[a], "records": np.array(records)[b]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
