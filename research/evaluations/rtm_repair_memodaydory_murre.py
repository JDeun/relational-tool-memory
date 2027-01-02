"""MURRE. Reconstruct FULMAR work from the first split and prefix length."""

import json
import sys
from itertools import product
from typing import NamedTuple

SEEDS = (1835101, 1835102, 1835103)
WIDTH = {"cdf": 1, "gumbel": 32}
TEMPS = (0.5, 1.5)
PHASES = ("edit", "undo", "redo")
TOOLS = 8
BLOCK = 32
HELD = 7
SIZE = TOOLS * BLOCK
LENGTH = 16
PREFILL = 4
CACHE = (24 + 36) * 8 + 5 * 2


class Step(NamedTuple):
    first: int
    b: int
    changed: bool

    @property
    def success(self):
        return self.b < LENGTH and self.first >= self.b

    @property
    def generated(self):
        return self.b if self.success else LENGTH


def decode(record):
    steps = []
    for first, b, changed in zip(
        record["first"], record["b"], record["changed"], strict=True
    ):
        if type(first) is not int or not 0 <= first <= LENGTH:
            raise ValueError("invalid first split")
        if type(b) is not int or b not in (0, 1, 2, 4, 8, LENGTH):
            raise ValueError("invalid prefix")
        if type(changed) is not bool:
            raise ValueError("invalid state flag")
        s = Step(first, b, changed)
        if s.success and first != LENGTH:
            raise ArithmeticError("copied suffix contains a split")
        steps.append(s)
    if len(steps) != SIZE:
        raise ValueError("incomplete phase")
    if sum(s.generated for s in steps) != record["generated"]:
        raise ArithmeticError("generated work disagrees")
    if sum(s.success for s in steps) != record["success"]:
        raise ArithmeticError("replay success count disagrees")
    if not 0 <= record["max_abs"] <= 1e-10:
        raise ArithmeticError("state not restored")
    return steps


def index(data):
    cases = {}
    for case in data["cases"]:
        key = case["mode"], case["temp"], case["direct"], case["seed"]
        if type(case["direct"]) is not bool or key in cases:
            raise ValueError("bad or duplicate case")
        phases = case["phases"]
        if set(phases) != set(PHASES):
            raise ValueError("phase coverage")
        reads = {p: decode(phases[p]) for p in PHASES}
        if reads["edit"] != reads["redo"]:
            raise ArithmeticError("reapplication differs")
        for p, steps in reads.items():
            for i, step in enumerate(steps):
                control = p == "undo" or i // BLOCK == HELD
                if control and (step.changed or step.first != LENGTH):
                    raise ArithmeticError("control or withdrawal changed")
        cases[key] = reads
    if set(cases) != set(product(WIDTH, TEMPS, (False, True), SEEDS)):
        raise ValueError("incomplete input")
    return cases


def count(steps):
    n = len(steps)
    saved = sum(LENGTH - s.generated for s in steps)
    return {
        "changed": sum(s.changed for s in steps),
        "split": sum(s.first < LENGTH for s in steps),
        "success": sum(s.success for s in steps),
        "no_certificate": sum(s.b == LENGTH for s in steps),
        "failed_prefix": sum(s.b < LENGTH and s.first < s.b for s in steps),
        "generated": LENGTH * n - saved,
        "copied": saved,
        "prefill": PREFILL * n,
    }


def prep(n, mode):
    draws = n * LENGTH * WIDTH[mode]
    return {
        "original_prefill": n * PREFILL,
        "original_generated": n * LENGTH,
        "random_values": draws,
        "random_bytes": draws * 8,
        "cache_bytes": n * CACHE,
    }


def totals(rows, mode):
    # Group by edit-time state difference, retaining the same rows on undo.
    n = len(rows)
    parts = {p: count([row[p] for _, row in rows]) for p in PHASES}
    combined = {k: sum(d[k] for d in parts.values()) for k in parts["edit"]}
    original = prep(n, mode)
    common = (
        original["original_generated"]
        + original["original_prefill"]
        + combined["prefill"]
    )
    return {
        "rows": n,
        "preparation": original,
        "phases": parts,
        "total": combined,
        "all_steps": common + combined["generated"],
        "full_steps": common + n * LENGTH * len(PHASES),
    }


def omit(rows):
    # Exclude a tool from all seeds and all phases, never a single row.
    saved = {}
    for p in PHASES:
        saved[p] = [
            sum(LENGTH - row[p].generated for t, row in rows if t != tool)
            for tool in range(HELD)
        ]
    saved["total"] = [sum(x) for x in zip(*saved.values(), strict=True)]
    return {
        "saved": saved,
        "strict": {p: min(xs) > 0 for p, xs in saved.items()},
    }


def compare(matrix, direct):
    result = {}
    for p in PHASES:
        pairs = [(a[p], b[p]) for (_, a), (_, b) in zip(matrix, direct, strict=True)]
        result[p] = {
            f: sum(getattr(a, f) != getattr(b, f) for a, b in pairs)
            for f in ("first", "b", "changed", "success", "generated")
        }
        result[p]["any"] = sum(a != b for a, b in pairs)
        result[p]["matrix_minus_direct"] = sum(
            a.generated - b.generated for a, b in pairs
        )
    return result


def report(cases, mode, temp):
    paths = {}
    paired = []
    for direct in (False, True):
        rows = []
        for seed in SEEDS:
            case = cases[mode, temp, direct, seed]
            rows.extend(
                (i // BLOCK, {p: case[p][i] for p in PHASES}) for i in range(SIZE)
            )
        paired.append(rows)
        exposed = [(t, row) for t, row in rows if t != HELD]
        active = [(t, row) for t, row in exposed if row["edit"].changed]
        paths["direct" if direct else "matrix"] = {
            "all": totals(rows, mode),
            "held": totals([(t, r) for t, r in rows if t == HELD], mode),
            "exposed": totals(exposed, mode),
            "active": totals(active, mode),
            "omit_exposed": omit(exposed),
            "omit_active": omit(active),
        }
    return {"paths": paths, "different_rows": compare(*paired)}


def evaluate(data):
    cases = index(data)
    return {
        "scope": {
            "active": "Exposed and changed at edit. Same cohort across all phases.",
            "omit": "Saved generated tokens excluding one exposed tool, in ID order.",
            "storage": "Cache per original row. Random table shared across temperatures, phases and paths.",
            "limits": "Work counts exclude radius and map arithmetic. No timing or RSS inference. Token equality checked by FULMAR.",
        },
        "cache_bytes_per_row": CACHE,
        "unique_random_bytes_all_rows": {
            m: prep(len(SEEDS) * SIZE, m)["random_bytes"] for m in WIDTH
        },
        "by_mode": {m: {str(t): report(cases, m, t) for t in TEMPS} for m in WIDTH},
    }


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as file:
        result = evaluate(json.load(file))
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
