"""FERRET. Reconstruct certificate costs from first divergence and threshold data."""

import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

SEEDS = (1826101, 1826102, 1826103)
LENGTH = 16
BOUNDS = (0, 1, 2, 4, 8)
METHODS = (*map(str, BOUNDS), "adaptive")
COHORTS = {"all": slice(None), "exposed": slice(224), "held": slice(224, 256)}


def decisions(first, passed, method):
    """A split at zero-based index j invalidates every prefix longer than j."""
    if first not in range(LENGTH + 1) or passed not in (*BOUNDS, LENGTH):
        raise ValueError("invalid split or radius index")
    if method not in METHODS:
        raise ValueError("unknown method")
    if method == "adaptive":
        b = passed if passed < LENGTH else 0
        checks = BOUNDS.index(b) + 1 if passed < LENGTH else len(BOUNDS)
    else:
        b = int(method)
        checks = 1
    branch = first < b
    radius = passed <= b
    success = radius and not branch
    if success and first != LENGTH:
        raise ArithmeticError("certified suffix contains a divergence")
    # Every failed trial continues from the already computed state. A failed
    # adaptive scan starts full generation immediately with zero trial tokens.
    return {
        "success": int(success),
        "branch_before_b": int(branch),
        "radius_failure_without_branch": int(not radius and not branch),
        "radius_pass_but_branch": int(radius and branch),
        "unchanged_failed": int(first == LENGTH and not success),
        "prefix": b,
        "prefix_failed": b * int(not success),
        "remaining_failed": (LENGTH - b) * int(not success),
        "generated": b if success else LENGTH,
        "copied": LENGTH - b if success else 0,
        "radius_checks": checks,
    }


def summarize(first, passed):
    if not first or len(first) != len(passed):
        raise ValueError("need paired observations")
    rows = len(first)
    full = LENGTH * rows
    optimistic = sum(LENGTH - j for j in first)
    methods = {}
    for method in METHODS:
        counts = Counter()
        for split, bound in zip(first, passed, strict=True):
            counts.update(decisions(split, bound, method))
        if not (
            counts["generated"] + counts["copied"] == full
            and counts["generated"] == counts["prefix"] + counts["remaining_failed"]
            and counts["generated"] >= optimistic
            and counts["success"]
            + counts["branch_before_b"]
            + counts["radius_failure_without_branch"]
            == rows
        ):
            raise ArithmeticError("count decomposition failed")
        methods[method] = {
            **counts,
            "steps_with_prefill": 4 * rows + counts["generated"],
            "above_oracle": counts["generated"] - optimistic,
            "map_applications": counts["success"],
            "apply_mul": 72 * counts["success"],
            "apply_add": 72 * counts["success"],
        }
    return {
        "rows": rows,
        "changed": sum(j < LENGTH for j in first),
        "common_prefill": 4 * rows,
        "full": {"generated": full, "steps_with_prefill": full + 4 * rows},
        "oracle": {
            "generated": optimistic,
            "steps_with_prefill": optimistic + 4 * rows,
            "prefix_cache_needed": sum(0 < j < LENGTH for j in first),
            "terminal_cache_needed": first.count(LENGTH),
        },
        "methods": methods,
    }


def preparation(rows):
    """Charge the original trace once across two edits of the same sequence."""
    steps = LENGTH * rows
    return {
        "original_rows": rows,
        "edited_rows": 2 * rows,
        "base_generation": steps,
        "map_transports": steps,
        "directions": steps,
        "closed_form_radii": steps,
        "map_build_mul": 288 * steps,
        "map_build_add": 180 * steps,
        "directions_mul": 36 * steps,
        "directions_add": 24 * steps,
        "retained_fixed": 61 * rows,
        "retained_adaptive": 65 * rows,
    }


def cohort(cases, selected):
    first, passed = [], []
    for case in cases:
        first.extend(case["first"][selected])
        passed.extend(case["pass_from"][selected])
    return summarize(first, passed)


def evaluate(stoat):
    cases = stoat["cases"]
    keys = [(x["seed"], x["flipped"], x["direct"]) for x in cases]
    expected = set(product(SEEDS, (1, 3), (False, True)))
    if set(keys) != expected or len(keys) != len(expected):
        raise ValueError("missing, extra or duplicated STOAT case")
    paired = dict(zip(keys, cases, strict=True))
    checks = []
    for (seed, flipped, direct), case in paired.items():
        if len(case["first"]) != 256 or len(case["pass_from"]) != 256:
            raise ValueError("need all 256 tool-major rows")
        if any(j != LENGTH for j in case["first"][224:]):
            raise ArithmeticError("unchanged tool diverged")
        totals = cohort([case], COHORTS["all"])
        for method, row in totals["methods"].items():
            for key in ("success", "generated"):
                if row[key] != case["methods"][method][key]:
                    raise ArithmeticError((seed, flipped, direct, method, key))
        if direct:
            other = paired[seed, flipped, False]
            checks.append(
                {
                    "seed": seed,
                    "flipped": flipped,
                    "different_first": sum(
                        x != y
                        for x, y in zip(case["first"], other["first"], strict=True)
                    ),
                    "different_pass": sum(
                        x != y
                        for x, y in zip(
                            case["pass_from"], other["pass_from"], strict=True
                        )
                    ),
                }
            )
    paths = {}
    for flag, name in ((False, "matrix"), (True, "direct")):
        group = [c for c in cases if c["direct"] == flag]
        paths[name] = {}
        for key, selected in COHORTS.items():
            totals = cohort(group, selected)
            paths[name][key] = {
                "both_edits": totals,
                "preparation": preparation(totals["rows"] // 2),
                "edits": {
                    str(k): cohort([c for c in group if c["flipped"] == k], selected)
                    for k in (1, 3)
                },
            }
    return {
        "cases_checked": len(cases),
        "paired": checks,
        "equal_counts": paths["matrix"] == paths["direct"],
        "paths": paths,
        "scope": {
            "rows": "Tool 7 is held fixed. Both edit sizes share original rows. Direct and matrix paths are paired.",
            "oracle": "Know first change j for free. Generate 16-j tokens. A reusable corrected prefix or terminal cache is assumed at no charge.",
            "checks": "One check per fixed trial. Adaptive scans in increasing order, with no trial prefix if none pass.",
            "retained": "Per original row, 24 matrix entries at t=3, 36 final map entries and one or five radii. Full replay needs none of these.",
            "operations": "Map build uses three basis directions. Apply has 24 three-term products and 24 state additions. Counts exclude network internals, norms, radius arithmetic, scratch and transfers.",
            "comparison": "Equal generated counts give no RTM advantage. Split indices alone cannot establish token identity. No timing or peak RSS inference.",
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
