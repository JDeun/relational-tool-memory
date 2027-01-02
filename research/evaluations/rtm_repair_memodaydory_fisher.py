"""FISHER. Audit generation counts and retained bytes on exposed, changed rows."""

import json
import sys
from itertools import product
from pathlib import Path
from typing import NamedTuple

SEEDS = (1827101, 1827102, 1827103)
EDITS = (1, 3)
ROWS = 256
LENGTH = 16
TOOLS = 7
BLOCK = 32
CUTS = (0, 1, 2, 4, 8, LENGTH)
BYTES = {
    "fixed": 61 * 8,
    "adaptive": 65 * 8,
    "down": 60 * 8 + 10,
    "halfmap": 24 * 8 + 36 * 2 + 10,
}


class Row(NamedTuple):
    seed: int
    flipped: int
    index: int
    generated: dict


def required(first, cut):
    if type(first) is not int or first not in range(LENGTH + 1):
        raise ValueError("invalid first change")
    if type(cut) is not int or cut not in CUTS:
        raise ValueError("invalid prefix")
    return LENGTH if cut == LENGTH or first < cut else cut


def audit(case):
    """Check all rows before restricting to those with a nonzero correction."""
    first, changed = case["first"], case["changed"]
    if (
        len(first) != ROWS
        or len(changed) != ROWS
        or any(type(b) is not bool for b in changed)
    ):
        raise ValueError("invalid trace lengths or change flags")
    generated, report = {}, {}
    for name, size in BYTES.items():
        trial = case["methods"][name]
        cuts = trial["cuts"]
        if name == "fixed" and any(k not in (4, LENGTH) for k in cuts):
            raise ValueError("invalid fixed prefix")
        generated[name] = [required(j, k) for j, k in zip(first, cuts, strict=True)]
        count = sum(generated[name])
        if count != trial["generated"] or size != trial["bytes"]:
            raise ArithmeticError(f"count or storage mismatch for {name}")
        unsafe = sum(k <= j < LENGTH for j, k in zip(first, cuts, strict=True))
        report[name] = {
            "generated": count,
            "unsafe": unsafe,
            "state_errors": trial["state_errors"],
            "token_errors": trial["token_errors"],
            "bytes": ROWS * size,
        }
    rows = [
        Row(case["seed"], case["flipped"], i, {k: v[i] for k, v in generated.items()})
        for i in range(TOOLS * BLOCK)
        if changed[i]
    ]
    return rows, report


def totals(rows):
    # Reuse the same original cache across two interventions on the same row.
    unique = len({(r.seed, r.index) for r in rows})
    gen = {k: sum(r.generated[k] for r in rows) for k in BYTES}
    return {
        "rows": len(rows),
        "unique_prefixes": unique,
        "full": LENGTH * len(rows),
        "generated": gen,
        "bytes": {k: n * unique for k, n in BYTES.items()},
        "saved_vs_fixed": {k: gen["fixed"] - v for k, v in gen.items()},
        "extra_vs_adaptive": gen["down"] - gen["adaptive"],
    }


def summary(rows):
    dropped = [totals([r for r in rows if r.index // BLOCK != t]) for t in range(TOOLS)]
    gain = {
        name: [x["saved_vs_fixed"][name] for x in dropped]
        for name in ("adaptive", "down")
    }
    return {
        **totals(rows),
        "drop_tool": dropped,
        "minimum_drop_gain": {name: min(values) for name, values in gain.items()},
        "strict_after_drop": {name: min(values) > 0 for name, values in gain.items()},
        "by_seed": {
            str(seed): totals([r for r in rows if r.seed == seed]) for seed in SEEDS
        },
    }


def grouped(rows):
    return {
        **{str(n): summary([r for r in rows if r.flipped == n]) for n in EDITS},
        "total": summary(rows),
    }


def paired(matrix, direct):
    def index(rows):
        return {(r.seed, r.flipped, r.index): r.generated for r in rows}

    a, b = index(matrix), index(direct)
    keys = a.keys() & b.keys()
    return {
        "both": len(keys),
        "matrix_only": len(a) - len(keys),
        "direct_only": len(b) - len(keys),
        "matrix_minus_direct": {k: sum(a[i][k] - b[i][k] for i in keys) for k in BYTES},
        "different_rows": {k: sum(a[i][k] != b[i][k] for i in keys) for k in BYTES},
    }


def evaluate(marten):
    cases = {}
    for case in marten["cases"]:
        key = (case["seed"], case["flipped"], case["direct"])
        if type(key[2]) is not bool or key in cases:
            raise ValueError("invalid or duplicate case")
        cases[key] = case
    if set(cases) != set(product(SEEDS, EDITS, (False, True))):
        raise ValueError("missing or unexpected case")
    exposed = {"matrix": [], "direct": []}
    checks = []
    for seed, n, direct in sorted(cases):
        rows, report = audit(cases[seed, n, direct])
        exposed["direct" if direct else "matrix"].extend(rows)
        checks.append({"seed": seed, "flipped": n, "direct": direct, "methods": report})
    ok = {
        name: all(
            not row["methods"][name][key]
            for row in checks
            for key in ("state_errors", "token_errors", "unsafe")
        )
        for name in BYTES
    }
    return {
        "bytes_per_row": BYTES,
        "checks_all": checks,
        "preserved": ok,
        "exposed": {k: grouped(rows) for k, rows in exposed.items()},
        "paired": {
            **{
                str(n): paired(
                    *[
                        [r for r in exposed[k] if r.flipped == n]
                        for k in ("matrix", "direct")
                    ]
                )
                for n in EDITS
            },
            "total": paired(exposed["matrix"], exposed["direct"]),
        },
    }


if __name__ == "__main__":
    out = evaluate(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(out, sort_keys=True, separators=(",", ":")))
