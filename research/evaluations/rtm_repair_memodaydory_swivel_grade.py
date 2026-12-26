"""SWIVEL. Grade unsigned decisions, keeping each background intact."""

from itertools import product

MODES = ("A", "B", "XOR", "AND")
# Columns vary commands in the order 00, 01, 10, 11.
TARGETS = ((0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0), (0, 0, 0, 1))
# Each edge occurs once, from the zero to the one setting of that input.
EDGES = {"A": ((0, 2), (1, 3)), "B": ((0, 1), (2, 3))}
TRUE_DRIFT = (1, 6)


def _check(predictions, drift_counts):
    if (
        not isinstance(drift_counts, list)
        or len(drift_counts) != 2
        or any(type(d) is not int or not 0 <= d <= 16 for d in drift_counts)
    ):
        raise ValueError("Expected two estimated drift numerators out of 16")
    if (
        not isinstance(predictions, dict)
        or not isinstance(predictions.get("internal"), list)
        or not predictions["internal"]
    ):
        raise ValueError("Internal predictions must include at least one background")
    n = len(predictions["internal"])
    for rows in predictions.values():
        if not isinstance(rows, list) or len(rows) != n:
            raise ValueError("Unmatched backgrounds")
        for bg in rows:
            if not isinstance(bg, list) or len(bg) != 4:
                raise ValueError("Expected four modes")
            for row in bg:
                if (
                    not isinstance(row, list)
                    or len(row) != 4
                    or any(type(x) is not int or x not in (0, 1) for x in row)
                ):
                    raise ValueError("Expected four binary command predictions")
    return n


def _noise(hits, questions, estimates):
    # A common sign applied to prediction and target cancels. Grouping the
    # decisions by their unsigned error bit is exact for this shared policy.
    stats = {
        name: {"hits": 0, "calls": 0, "fixed": 0, "lost": 0}
        for name in ("pre", "always", "select")
    }
    for truth, estimate in zip(TRUE_DRIFT, estimates, strict=True):
        policies = {"pre": False, "always": True, "select": estimate > 4}
        for i, k in product(range(16), range(4)):
            drift = int(i < truth)
            signal = drift ^ int(k == 0)
            for error, weight in ((0, hits), (1, questions - hits)):
                before = error == drift
                for name, ask in policies.items():
                    after = (error ^ (signal if ask else 0)) == drift
                    counts = stats[name]
                    counts["hits"] += weight * after
                    counts["calls"] += weight * ask
                    counts["fixed"] += weight * (after and not before)
                    counts["lost"] += weight * (before and not after)
    for counts in stats.values():
        if stats["pre"]["hits"] + counts["fixed"] - counts["lost"] != counts["hits"]:
            raise ArithmeticError("Inconsistent correction accounting")
    return stats


def _arm(rows, estimates):
    modes = {mode: {"hits": 0, "perfect": 0, "constant": 0} for mode in MODES}
    transitions = {
        axis: {
            kind: {"pairs": 0, "matched": 0, "bothCorrect": 0}
            for kind in ("flip", "hold")
        }
        for axis in EDGES
    }
    for bg in rows:
        for mode, row, target in zip(MODES, bg, TARGETS, strict=True):
            correct = [x == y for x, y in zip(row, target, strict=True)]
            modes[mode]["hits"] += sum(correct)
            modes[mode]["perfect"] += all(correct)
            modes[mode]["constant"] += len(set(row)) == 1
            for axis, edges in EDGES.items():
                for i, j in edges:
                    flip = target[i] != target[j]
                    cell = transitions[axis]["flip" if flip else "hold"]
                    cell["pairs"] += 1
                    cell["matched"] += (row[i] != row[j]) == flip
                    cell["bothCorrect"] += correct[i] and correct[j]
    totals = {
        k: sum(m[k] for m in modes.values()) for k in ("hits", "perfect", "constant")
    }
    return {
        **totals,
        "byMode": modes,
        "transitions": transitions,
        "bothCorrect": sum(
            t["bothCorrect"] for axis in transitions.values() for t in axis.values()
        ),
        "noise": _noise(totals["hits"], 16 * len(rows), estimates),
    }


def _compare(internal, other):
    fixed = lost = 0
    changes = []
    for left, right in zip(internal, other, strict=True):
        before = fixed - lost
        for a, b, target in zip(left, right, TARGETS, strict=True):
            for x, y, t in zip(a, b, target, strict=True):
                fixed += x == t and y != t
                lost += x != t and y == t
        changes.append(fixed - lost - before)
    delta = fixed - lost
    return {
        "fixed": fixed,
        "lost": lost,
        "delta": delta,
        "worstLeaveOneOut": delta - max(changes),
    }


def grade(predictions, drift_counts):
    """Count background-level contrasts. Noise cells are weights, not observations."""
    n = _check(predictions, drift_counts)
    arms = {name: _arm(rows, drift_counts) for name, rows in predictions.items()}
    comparisons = {}
    for name, rows in predictions.items():
        if name == "internal":
            continue
        comparisons[name] = {
            **_compare(predictions["internal"], rows),
            "perfectDelta": arms["internal"]["perfect"] - arms[name]["perfect"],
            "bothCorrectDelta": arms["internal"]["bothCorrect"]
            - arms[name]["bothCorrect"],
        }
    return {
        "backgrounds": n,
        "questions": 16 * n,
        "quartets": 4 * n,
        "noiseDenominator": 16 * n * len(TRUE_DRIFT) * 16 * 4,
        "arms": arms,
        "comparisons": comparisons,
    }
