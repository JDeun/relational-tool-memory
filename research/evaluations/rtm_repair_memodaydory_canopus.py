"""CANOPUS. How many fixed original coordinates make a summary editable?"""

import json
from itertools import product

import rtm_repair_memodaydory_apogee as ap
import rtm_repair_memodaydory_sirius as s


def positions(mask, width):
    """Oldest first. An index names the bit to flip, not its previous value."""
    return [i for i in range(1, width + 1) if mask & (1 << (width - i))]


def transitions(labels, mask):
    """Build an exact updater or find two latent histories with incompatible targets.

    Retained bits refer to the available word before the edit. They themselves
    update by a known flip. Hence a single-step decoder valid on the full input
    domain always yields a closed transition on reachable augmented states.
    """
    size = len(labels)
    if not size or size & (size - 1) or not 0 <= mask < size:
        raise ValueError("need one label per word and a valid retention mask")
    bits = tuple(1 << i for i in reversed(range(size.bit_length() - 1)))
    keys = [(label, word & mask) for word, label in enumerate(labels)]
    step = {}
    for word, key in enumerate(keys):
        outputs = tuple(labels[word ^ b] for b in bits)
        if step.setdefault(key, outputs) != outputs:
            return None
    graph = {
        key: tuple(
            (out, key[1] ^ (b & mask)) for b, out in zip(bits, outputs, strict=True)
        )
        for key, outputs in step.items()
    }
    # Each transition is its own inverse, including the retained coordinates.
    for key, targets in graph.items():
        for i, nxt in enumerate(targets):
            if nxt not in graph or graph[nxt][i] != key:
                raise ArithmeticError("withdrawal failed")
    return graph


def analyze(labels):
    lower = ap.minimum(labels)
    size = len(labels)
    width = size.bit_length() - 1
    cell_bits = (lower["now"] - 1).bit_length()
    # Independent all-edit certificate. Two histories are interchangeable
    # under arbitrary corrections iff their difference preserves every label.
    bad = {x ^ y for x in range(size) for y in range(x) if labels[x] == labels[y]}
    bad = {d for d in bad if any(labels[x] != labels[x ^ d] for x in range(size))}
    one = [0] * (width + 1)
    many = [0] * (width + 1)
    valid = []
    for mask in range(size):
        table = transitions(labels, mask)
        arbitrary = all(d & mask for d in bad)
        k = mask.bit_count()
        one[k] += table is not None
        many[k] += arbitrary
        if (table is not None) != arbitrary:
            raise ArithmeticError("disagreement with all-edit certificate")
        if table is None:
            continue
        if len(table) < lower["arbitrary"]:
            raise ArithmeticError("below unrestricted minimum")
        valid.append((k, len(table), positions(mask, width)))

    k, reachable, kept = min(valid)
    ties = sorted((n, p) for count, n, p in valid if count == k)
    return {
        "cells": lower["now"],
        "cell_bits": cell_bits,
        "tested_masks": size,
        "one_flip_feasible": one,
        "arbitrary_feasible": many,
        "one_flip_min_bits": one.index(next(x for x in one if x)),
        "arbitrary_min_bits": k,
        "fixed_bits": cell_bits + k,
        "reachable": reachable,
        "dense_bits": (reachable - 1).bit_length(),
        "positions": kept,
        "minimum_masks": [{"positions": p, "reachable": n} for n, p in ties],
        "minimum_partition": lower,
        "arbitrary_partition_bits": (lower["arbitrary"] - 1).bit_length(),
        "transition_entries": reachable * width,
    }


def study():
    book = s.z.compile_book()
    width = 8
    rows = []
    for limit in s.l.SIZES:
        table = s.make_table(book, s.z.RATES, width, limit, True)
        labels = [table.lookup(bits) for bits in product((0, 1), repeat=width)]
        if len(set(labels)) != len(table.decoder):
            raise ArithmeticError("unreachable cell")
        rows.append({"limit": limit, **analyze(labels)})
    return {
        "study": "CANOPUS",
        "steps": width,
        "rows": rows,
        "units": "Feasible counts indexed by retained bit count. Retain bits from the stored word. Position 1 is oldest. Minimize positions retained, then reachable combinations, then lexicographic positions. Fixed bits exclude shared lookup and transition tables. Dense bits assume joint coding. Partition minima allow arbitrary encodings.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
