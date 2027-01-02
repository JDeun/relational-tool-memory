"""Freeze the first structurally valid assignment for blind validation C."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_slope_prepare as old
from rtm_repair_memodaydory_digit_score import observed
from rtm_repair_memodaydory_flow_cases import ROWS
from rtm_repair_memodaydory_formula_tokens import _operator, _quantity
from rtm_repair_memodaydory_unit_tokens import normalize


def stable(source, modified):
    for (question, *before), (_, *after) in zip(source, modified, strict=True):
        if not any(ch.isdigit() for ch in question):
            continue
        q = normalize(question)
        limit = _quantity(q)
        op = _operator(q, limit)

        def compare(report, limit=limit, op=op):
            value = _quantity(report)
            if value[2] != limit[2]:
                raise ValueError("Units do not agree")
            x, y = int(value[1]), int(limit[1])
            return x > y if op == ">" else x < y

        if any(compare(a) != compare(b) for a, b in zip(before, after, strict=True)):
            return False
    return True


def select():
    rows = np.asarray(ROWS)
    items = old._sentences(rows)
    if (
        "" in items
        or len(items) != 96
        or any(
            items & old._sentences(other)
            for other in (*old._prior_panels(), *old.PANELS)
        )
    ):
        raise ValueError("Require 96 disjoint normalized sentences")
    for seed in range(985101, 1985101):
        codes, layout = old.design(seed)
        records = old.materialize(rows, seed)
        text = np.asarray(
            [
                old.variant(record, int(codes[slot // 4]), int(slot % 2))
                for record, slot in zip(records, layout.ravel(), strict=True)
            ]
        )
        flags = observed(text.tolist())
        if not (flags.sum(axis=1) == 4).all():
            continue
        conflict = (layout // 2 % 2 == codes[layout // 4] // 4).ravel()
        if (
            (flags[1] & conflict).any()
            or (flags[2] & ~conflict).any()
            or not stable(records, text)
        ):
            continue
        return seed, text
    raise ValueError("No valid assignment found")


def prepare(folder):
    seed, text = select()
    path = folder / "questions.npz"
    with path.open("xb") as f:
        np.savez(f, text=text)
    print(seed, io.sha(path))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
