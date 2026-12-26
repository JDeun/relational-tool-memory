"""Supplementary slices fixed after wording review but before opening the scores."""

import numpy as np
import rtm_repair_memosplit_data as p
import rtm_repair_memotutor_policy as tutor
from rtm_repair_memodispute_score import outcomes


def sensitivity(a, target, keep, group, kind):
    # English families 1,2,5,7 and Korean family 1, each seventh condition.
    flag = (kind == 6) & np.isin(group, [0, 1, 4, 6, 8])
    if flag.sum() != 5:
        raise ValueError("Expected five flagged wordings")
    correct = ((a == target[None, :, :, None]) | ~keep[..., None]).all(2)
    counts = correct[:, ~flag].sum(1)
    return counts


def attribution(logits, pick, reply, target, keep, kind):
    # Perfect selection and perfect answers need not coincide after averaging.
    # The wording table orders positive before negative. Candidate signs are reversed.
    expected = kind ^ 1
    rows = []
    for j in (0, 1):
        idx = 1 + reply[j]
        sel = np.take_along_axis(pick[j], idx[None, None, :, None], axis=-1)[..., 0]
        row = (
            np.take_along_axis(logits[j], idx[None, None, :, None, None], axis=3)[
                ..., 0, :
            ]
            > 0
        )
        good = ((row == target) | ~keep[j]).all(-1)
        hit = sel == expected
        rows.append(
            np.stack(
                [
                    (hit & good).sum(-1),
                    (hit & ~good).sum(-1),
                    (~hit & good).sum(-1),
                    (~hit & ~good).sum(-1),
                ],
                -1,
            )
        )
    return np.stack(rows)


def report():
    h = p.io.load(p.file(8218, "policy"), p.PINS[8218])
    z = p.io.load(p.file(8219, "score"), p.PINS[8219])
    t = p.io.load(tutor.DEST, p.PINS[8224])
    a = outcomes(h["actions"], z["reply"])
    counts = sensitivity(a, z["target"], z["keep"], z["group"], z["kind"])
    sel = attribution(
        t["logits"], t["pick"], z["reply"], z["target"], z["keep"], z["kind"]
    )
    return counts, sel


if __name__ == "__main__":
    counts, sel = report()
    print(
        "123 unflagged prompt successes per model (slot, noCheck, opposite, external, direct nearest, direct best)"
    )
    print(np.column_stack([counts[:, [0, 7, 33, 2, 10]], counts[:, 9:33].max(1)]))
    print(
        "Mean counts across seeds by model and auxiliary loss (both right, only top candidate right, only final decisions right, both wrong)"
    )
    print(sel.mean(1))
