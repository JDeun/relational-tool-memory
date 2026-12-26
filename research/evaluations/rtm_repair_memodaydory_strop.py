"""STROP: order, constants and local edits of two binary commands.

A read is an activation of the body and its first operator. The same
dependency mask and saved first-stage values are available to both paths.
No timing, memory, or pretrained-model claims follow from these counts.
"""

import json
from collections import Counter
from itertools import product
from typing import NamedTuple

BITS = (0, 1)
INPUTS = tuple(product(BITS, repeat=2))
FIRST = ("keep", "invert")
LAST = (*FIRST, "off", "on")
RELATIONS = {
    "A": lambda a, b: a,
    "B": lambda a, b: b,
    "XOR": lambda a, b: a ^ b,
    "AND": lambda a, b: a & b,
    "OR": lambda a, b: a | b,
}
EDGES = (((0, 2), (1, 3)), ((0, 1), (2, 3)))


def actuator(name, x):
    """Only the calibration instrument and scorer have access to this function."""
    if name == "keep":
        return x
    if name == "invert":
        return 1 - x
    if name in ("off", "on"):
        return int(name == "on")
    raise ValueError("Unknown operation")


class Line(NamedTuple):
    slope: int
    intercept: int

    def __call__(self, x):
        return self.slope * x + self.intercept

    def then(self, correction):
        return Line(correction.slope * self.slope, correction(self.intercept))


def recover(pair):
    y0, y1 = pair
    if y0 not in BITS or y1 not in BITS:
        raise ValueError("Expected two observed bits")
    return Line(y1 - y0, y0)


class Slot(NamedTuple):
    first: tuple
    last: tuple

    def direct(self, x):
        return self.last[self.first[x]]

    def affine(self):
        return recover(self.first).then(recover(self.last))


class State(NamedTuple):
    slots: tuple
    active: tuple
    decision: int


def replace(slots, side, final):
    new = list(slots)
    new[side] = Slot(slots[side].first, final)
    return tuple(new)


def dependencies(relation, slots):
    # Compile using two acquired operator images, never the current commands.
    support = [{s.direct(i) for i in BITS} for s in slots]
    return (
        len(support[0]) > 1
        and any(relation(0, b) != relation(1, b) for b in support[1]),
        len(support[1]) > 1
        and any(relation(a, 0) != relation(a, 1) for a in support[0]),
    )


def execute(relation, slots, read, previous=None):
    """Reuse only within one unchanged pair of bodies and first operators.

    A saved activation is the value before the final correction. Drop inactive
    activations, so restoring a previously skipped dependency may cost a read.
    """
    if previous is not None and any(
        s.first != p.first for s, p in zip(slots, previous.slots, strict=True)
    ):
        raise ValueError("Invalid first-stage cache")
    cache = previous.active if previous is not None else (None, None)
    active = [None, None]
    outputs = []
    for j, needed in enumerate(dependencies(relation, slots)):
        s = slots[j]
        if not needed:
            # Pick any reachable value, including a forced one. This branch
            # does not read the command, even when the other operand changes.
            outputs.append(s.direct(0))
            continue
        active[j] = s.first[read(j)] if cache[j] is None else cache[j]
        outputs.append(s.last[active[j]])
    return State(slots, tuple(active), relation(*outputs))


def checked(relation, slots, body, counts, phase, previous=None):
    reads = []

    def read(j):
        reads.append(j)
        return body[j]

    result = execute(relation, slots, read, previous)
    mask = dependencies(relation, slots)
    expected = [
        j for j in BITS if mask[j] and (previous is None or previous.active[j] is None)
    ]
    if reads != expected:
        raise ArithmeticError("Repeated or unnecessary activation")
    counts[phase + "Rows"] += 1
    counts[phase + "Reads"] += len(reads)
    counts[phase + "Reused"] += sum(mask) - len(reads)
    counts[phase + "Skipped"] += 2 - sum(mask)
    return result


def truth(relation, specs, body):
    return relation(
        *(
            actuator(last, actuator(first, x))
            for (first, last), x in zip(specs, body, strict=True)
        )
    )


def order(observed):
    counts = Counter()
    for first, last, x in product(FIRST, LAST, BITS):
        s = Slot(observed[first], observed[last])
        goal = actuator(last, actuator(first, x))
        if s.affine()(x) != goal or s.direct(x) != goal:
            raise ArithmeticError("Unary reconstruction failed")
        wrong = recover(s.last).then(recover(s.first))(x)
        counts["rows"] += 1
        counts["differentReversed"] += wrong != goal
        counts["differentWithoutForcing"] += last in FIRST and wrong != goal
        counts["forced"] += last not in FIRST
    if counts["differentReversed"] != 4 or counts["differentWithoutForcing"]:
        raise ArithmeticError("Unexpected order contrast")
    return dict(counts)


def edits(relation, specs, observed, body, old, counts):
    for side, final in product(BITS, LAST):
        if final == specs[side][1]:
            continue
        other = 1 - side
        changed = replace(old.slots, side, observed[final])
        updated = checked(relation, changed, body, counts, "edit", old)
        fresh = checked(relation, changed, body, counts, "fresh")
        rollback = replace(changed, side, old.slots[side].last)
        undo = checked(relation, rollback, body, counts, "undo", updated)
        again = checked(
            relation,
            replace(rollback, side, observed[final]),
            body,
            counts,
            "reapply",
            undo,
        )
        if fresh != updated or undo != old or again != updated:
            raise ArithmeticError("Selective state differs from recomputation")
        for state in (updated, undo, again):
            if (
                state.slots[other] is not old.slots[other]
                or state.slots[side].first is not old.slots[side].first
            ):
                raise ArithmeticError("Changed unaffected operator memory")
        new_specs = list(specs)
        new_specs[side] = (specs[side][0], final)
        target = truth(relation, new_specs, body)
        if updated.decision != target:
            raise ArithmeticError("Bad edited answer")
        counts["side" + "AB"[side]] += 1
        counts["exactEditAndReplay"] += 1
        counts["flip" if target != old.decision else "hold"] += 1
        counts["newlyNeededOther"] += (
            old.active[other] is None and updated.active[other] is not None
        )


def report():
    observed = {k: tuple(actuator(k, x) for x in BITS) for k in LAST}
    choices = tuple(product(FIRST, LAST))
    summary = {}
    total = Counter()
    for name, relation in RELATIONS.items():
        counts = Counter()
        for specs in product(choices, repeat=2):
            slots = tuple(Slot(observed[a], observed[b]) for a, b in specs)
            goal = [truth(relation, specs, body) for body in INPUTS]
            predicted = []
            for body in INPUTS:
                state = checked(relation, slots, body, counts, "initial")
                predicted.append(state.decision)
                direct = relation(*(slots[j].direct(body[j]) for j in BITS))
                affine = relation(*(slots[j].affine()(body[j]) for j in BITS))
                if direct != state.decision or affine != state.decision:
                    raise ArithmeticError("Direct and affine mismatch")
                edits(relation, specs, observed, body, state, counts)
            if goal != predicted:
                raise ArithmeticError("Wrong quartet")
            counts["perfectQuartets"] += 1
            counts["constantTruth" if len(set(goal)) == 1 else "variableTruth"] += 1
            counts["falseConstants"] += len(set(goal)) > 1 and len(set(predicted)) == 1
            for j, edges in enumerate(EDGES):
                for i, k in edges:
                    flip = goal[i] != goal[k]
                    if flip != (predicted[i] != predicted[k]):
                        raise ArithmeticError("Wrong body dependency")
                    counts["body" + "AB"[j] + ("Flip" if flip else "Hold")] += 1
        summary[name] = dict(counts)
        total.update(counts)
    if total["initialRows"] != 1280 or total["exactEditAndReplay"] != 7680:
        raise ArithmeticError("Missing cases")
    return {"unary": order(observed), "byRelation": summary, "total": dict(total)}


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
