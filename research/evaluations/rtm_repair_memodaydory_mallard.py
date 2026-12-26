"""MALLARD. Refine TERN output classes until every correction is deterministic."""

import json
from fractions import Fraction
from itertools import product

from rtm_repair_memodaydory_tern import policy

FIELDS = "ABCSUL"
GROUPS = ("none", "L", "UL", "SUL", FIELDS)


def signature(decision):
    action = decision.action
    if action == "stop":
        return action, decision.answers["stop"]
    # A linked D only replays U and cannot justify its positive cost.
    if action == "D" and decision.history[-1]:
        raise ArithmeticError("copy requested by optimal policy")
    return action, decision.answers[action + "-"], decision.answers[action + "+"]


def number(keys):
    """Assign class IDs by the first occurrence of each key."""
    ids = {}
    return [ids.setdefault(key, len(ids)) for key in keys]


def verify(outputs, classes, masks):
    """Each state must determine both the output and every successor state."""
    table = {}
    for i, state in enumerate(classes):
        row = outputs[i], tuple(classes[i ^ mask] for mask in masks)
        if table.setdefault(state, row) != row:
            raise ArithmeticError("ambiguous output or transition")
    for state, (_, targets) in table.items():
        for j, target in enumerate(targets):
            if table[target][1][j] != state:
                raise ArithmeticError("repeated correction did not restore state")


def refine(outputs, masks):
    classes = number(outputs)
    counts = [len(set(classes))]
    # At depth d, equivalence preserves all outputs after at most d corrections.
    while True:
        updated = number(
            (state, *(classes[i ^ mask] for mask in masks))
            for i, state in enumerate(classes)
        )
        if updated == classes:
            break
        classes = updated
        counts.append(len(set(classes)))
    verify(outputs, classes, masks)
    return {
        "states": counts[-1],
        "bits": (counts[-1] - 1).bit_length(),
        "depth": len(counts) - 1,
        "classes": classes,
        "counts": counts,
    }


def corrections(group):
    # Lexicographic order gives A the high bit and L the low bit.
    if group == "none":
        return ()
    return tuple(1 << (len(FIELDS) - 1 - FIELDS.index(field)) for field in group)


def study():
    histories = tuple(product(*[(-1, 1)] * 5, (0, 1)))
    outputs = {
        str(Fraction(q, 4)): [signature(policy(h, q)) for h in histories]
        for q in (1, 2, 3)
    }
    outputs["any"] = list(zip(*outputs.values(), strict=True))
    return {
        q: {group: refine(labels, corrections(group)) for group in GROUPS}
        for q, labels in outputs.items()
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, indent=2))
