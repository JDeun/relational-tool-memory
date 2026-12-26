"""PIPIT. Minimum memory for repeated corrections by exhaustive subset queries."""

import json
from fractions import Fraction
from itertools import combinations, product

from rtm_repair_memodaydory_tern import policy

FIELDS = "ABCSUL"
GROUPS = {
    "none": (),
    **{
        s: tuple(1 << FIELDS[::-1].index(k) for k in s)
        for s in ("L", "UL", "SUL", FIELDS)
    },
}


def signature(p):
    """Only a selected check needs replies. A copied D can never pay its cost."""
    if p.action == "stop":
        return p.action, p.answers["stop"]
    replies = tuple(p.answers[p.action + sign] for sign in "-+")
    if None in replies:
        raise ArithmeticError("optimal check has an impossible reply")
    return (p.action, *replies)


def partition(outputs, bits):
    """Compare complete output strings for all possible parities of the edits.

    In lexicographic order L is the low bit, so flipping fields is XOR on the
    history index. The shortest edit sequence for a subset flips each bit once.
    """
    counts, masks = [], []
    for depth in range(len(bits) + 1):
        masks.extend(sum(subset) for subset in combinations(bits, depth))
        labels = {}
        classes = []
        for i in range(len(outputs)):
            sequence = tuple(outputs[i ^ mask] for mask in masks)
            classes.append(labels.setdefault(sequence, len(labels)))
        counts.append(len(labels))

    # Each allowed flip must induce a deterministic transition on classes.
    for bit in bits:
        targets = {}
        for i, label in enumerate(classes):
            after = classes[i ^ bit]
            if targets.setdefault(label, after) != after:
                raise ArithmeticError("correction is ambiguous within one class")
    while len(counts) > 1 and counts[-1] == counts[-2]:
        counts.pop()
    return {
        "states": counts[-1],
        "bits": (counts[-1] - 1).bit_length(),
        "depth": len(counts) - 1,
        "classes": classes,
        "counts": counts,
    }


def study():
    histories = tuple(product(*[(-1, 1)] * 5, (0, 1)))
    tables = {
        str(Fraction(flips, 4)): [signature(policy(h, flips)) for h in histories]
        for flips in (1, 2, 3)
    }
    # A later choice of prior must preserve the answer for each possible q.
    tables["any"] = list(zip(*tables.values(), strict=True))
    return {
        q: {group: partition(outputs, bits) for group, bits in GROUPS.items()}
        for q, outputs in tables.items()
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, indent=2))
