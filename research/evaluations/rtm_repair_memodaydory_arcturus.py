"""ARCTURUS. Exact summary edits when only a fixed set of positions can change."""

import json
from itertools import combinations, product

import rtm_repair_memodaydory_canopus as c

WIDTH = 8
LIMIT = 8
COUNTS = (1, 2, 4)


def direct(labels, mask, once):
    """Canonical signatures from the complete set of reachable edits."""
    deltas = [
        d
        for d in range(len(labels))
        if d & mask == d and (not once or d.bit_count() <= 1)
    ]
    return c.ap.partition(
        tuple(labels[i ^ d] for d in deltas) for i in range(len(labels))
    )


def minima(labels, mask):
    """Refine the current cell partition under the permitted flip actions.

    After j rounds, equal colors mean identical outputs under all sequences
    of up to j flips. Repeating a position cancels, so a fixed point must
    reproduce the independent enumeration over subsets of those positions.
    """
    size = len(labels)
    if not size or size & (size - 1) or not 0 <= mask < size:
        raise ValueError("need a complete binary domain and a valid edit mask")
    flips = [1 << i for i in range(size.bit_length() - 1) if mask & (1 << i)]
    colors, initial = c.ap.partition(labels)
    depth = 0
    while True:
        nxt, total = c.ap.partition(
            (color, *(colors[word ^ b] for b in flips))
            for word, color in enumerate(colors)
        )
        if depth == 0:
            if (nxt, total) != direct(labels, mask, True):
                raise ArithmeticError("one-edit partition differs")
            once = total
        if nxt == colors:
            break
        depth += 1
        if depth > len(flips):
            raise ArithmeticError("too many refinement rounds")
        colors = nxt
    if (colors, total) != direct(labels, mask, False):
        raise ArithmeticError("arbitrary-edit partition differs")
    return {
        "now": initial,
        "one_flip": once,
        "one_flip_bits": (once - 1).bit_length(),
        "arbitrary": total,
        "arbitrary_bits": (total - 1).bit_length(),
        "depth": depth,
    }


def group(labels, count):
    width = len(labels).bit_length() - 1
    if not 1 <= count <= width:
        raise ValueError("invalid number of editable positions")
    cases = []
    for indices in combinations(range(1, width + 1), count):
        mask = sum(1 << (width - i) for i in indices)
        cases.append({"positions": c.positions(mask, width), **minima(labels, mask)})
    summary = {}
    for key in ("one_flip", "arbitrary"):
        lo = min(item[key] for item in cases)
        hi = max(item[key] for item in cases)
        summary[key] = {
            "min": lo,
            "max": hi,
            "minimum_positions": [
                item["positions"] for item in cases if item[key] == lo
            ],
            "maximum_positions": [
                item["positions"] for item in cases if item[key] == hi
            ],
        }
    return {
        "editable": count,
        "combinations": len(cases),
        "oldest": cases[0],
        "newest": cases[-1],
        "extra_states_needed": sum(r["one_flip"] < r["arbitrary"] for r in cases),
        "extra_bits_needed": sum(
            r["one_flip_bits"] < r["arbitrary_bits"] for r in cases
        ),
        "summary": summary,
        "cases": cases,
    }


def study():
    book = c.s.z.compile_book()
    table = c.s.make_table(book, c.s.z.RATES, WIDTH, LIMIT, True)
    labels = [table.lookup(bits) for bits in product((0, 1), repeat=WIDTH)]
    if len(set(labels)) != LIMIT:
        raise ArithmeticError("unexpected number of reachable cells")
    return {
        "study": "ARCTURUS",
        "steps": WIDTH,
        "cells": LIMIT,
        "rows": [group(labels, k) for k in COUNTS],
        "units": "Positions start at 1 for the oldest bit. State counts include the current cell output. Bits are joint fixed-width identifiers, excluding the transition table and any original archive. The editable set is fixed in advance. Every reachable output signature is checked against partition refinement.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
