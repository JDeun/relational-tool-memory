"""Reproducible Decimal observations and one-option target interventions."""

import json
import random
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal

STATES = ((2, "floor"), (2, "ceil"), (3, "floor"), (3, "ceil"))
SEEDS = {"train": 512101001, "A": 512101002, "B": 512101003}
_SPLITS = {"train": (6, 1, 4), "A": (4, 5, 6), "B": (4, 7, 8)}
_ROUNDING = {"floor": ROUND_FLOOR, "ceil": ROUND_CEILING}


def _run(state, operands):
    precision, direction = state
    ctx = Context(prec=precision, rounding=_ROUNDING[direction])
    results = []
    for operand in operands:
        value = format(ctx.plus(Decimal(operand)), "f")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        results.append(value)
    return results


def _draw(rng, low, high, middle, negative, seen):
    while True:
        d = rng.randint(low, high)
        a = rng.randint(1, 8)
        b = rng.randint(1, 8) if middle is None else middle
        c = rng.randint(1, 8)
        magnitude = f"{d}.{a}{b}{c}"
        if magnitude not in seen:
            seen.add(magnitude)
            return ("-" if negative else "") + magnitude


def _group(inputs):
    probes, targets = inputs[:2], inputs[2:]
    observed, answers, edits = [], [], []
    for index, state in enumerate(STATES):
        observed.append(_run(state, probes))
        answers.append(_run(state, targets))
        p, r = state
        other_p, other_r = STATES[3 - index]
        edits.append([_run((other_p, r), targets), _run((p, other_r), targets)])
    if (
        len({pair[0] for pair in observed}) != 3
        or len({tuple(pair) for pair in observed}) != 4
    ):
        raise ValueError("Unexpected probe partition")
    choices = []
    for column in zip(*answers, strict=True):
        ordered = sorted(column, key=lambda s: Decimal(s).copy_abs())
        if len({Decimal(s).copy_abs() for s in ordered}) != 4:
            raise ValueError("Target answers must be distinct")
        choices.append(ordered)
    return {
        "inputs": inputs,
        "observed": observed,
        "answers": answers,
        "choices": choices,
        "edits": edits,
    }


def build():
    panels = {}
    for tag, seed in SEEDS.items():
        rng = random.Random(seed)
        count, low, high = _SPLITS[tag]
        seen = set()
        groups = []
        for i in range(count):
            inputs = [
                _draw(rng, low, high, 0, i % 2 == 1, seen),
                _draw(rng, low, high, 9, i % 2 == 1, seen),
                _draw(rng, low, high, None, False, seen),
                _draw(rng, low, high, None, True, seen),
            ]
            groups.append(_group(inputs))
        panels[tag] = groups
    return panels


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=True, sort_keys=True, separators=(",", ":")))
