"""ALTAIR. Correct one known corruption using only the stored cell and position."""

import json
from collections import defaultdict
from fractions import Fraction as Q

import rtm_repair_memodaydory_sirius as s
from rtm_repair_memodaydory_sirius import l, n, z

METHODS = ("ignore", "mode", "posterior", "replay", "full")


def flip(bits, j):
    return bits[:j] + (1 - bits[j],) + bits[j + 1 :]


def organize(table, law):
    """Map (corrupt cell, zero-based index) to hidden alternatives for scoring."""
    groups = defaultdict(list)
    for x, u, d in law:
        target = table.lookup(x)
        for j in range(len(x)):
            old = table.lookup(flip(x, j))
            groups[old, j].append((target, x, u, d))
    return groups


def infer(hidden):
    """Choose the most likely clean cell and the posterior under the same input."""
    weights = defaultdict(int)
    up = down = 0
    for target, _, u, d in hidden:
        weights[target] += u + d
        up += u
        down += d
    mode = min(weights, key=lambda k: (-weights[k], k))
    return weights, mode, Q(up, up + down)


def witness(key, hidden):
    old, j = key
    examples = {}
    for target, x, _, _ in hidden:
        if target not in examples:
            examples[target] = {
                "stored": "".join(map(str, flip(x, j))),
                "clean": "".join(map(str, x)),
                "target": target,
            }
        if len(examples) == 2:
            break
    if len(examples) != 2:
        raise ValueError("no conflicting target")
    return {"cell": old, "position": j + 1, "examples": list(examples.values())}


def ambiguity(groups):
    ambiguous = ambiguous_mass = correct = unchanged = total = 0
    example = None
    for key, hidden in sorted(groups.items()):
        weights, mode, _ = infer(hidden)
        count = sum(weights.values())
        total += count
        correct += weights[mode]
        unchanged += weights.get(key[0], 0)
        if len(weights) > 1:
            ambiguous += 1
            ambiguous_mass += count
            if example is None:
                example = witness(key, hidden)
    return {
        "inputs": len(groups),
        "ambiguous": ambiguous,
        "ambiguous_mass": Q(ambiguous_mass, total),
        "best_restore": Q(correct, total),
        "ignore_restore": Q(unchanged, total),
        "witness": example,
    }


def measure(book, table, groups, mass):
    # U,D are the true masses of x. The corrupted word is never reweighted.
    sums = {m: [0] * 5 for m in METHODS}
    seen = 0
    for (old, _), hidden in groups.items():
        _, mode, posterior = infer(hidden)
        for target, _, u, d in hidden:
            seen += u + d
            beliefs = (
                table.decoder[old],
                table.decoder[mode],
                posterior,
                table.decoder[target],
                Q(u, u + d),
            )
            for key, q in zip(METHODS, beliefs, strict=True):
                row = book.raw(q)
                acc = sums[key]
                acc[0] += u if q >= n.HALF else d
                for k in range(4):
                    acc[k + 1] += u * row[k] + d * row[k + 4]
    if seen != mass:
        raise ArithmeticError("wrong denominator")
    denom = mass * book.mass
    scores = {}
    for key, (accuracy, hit, checks, audit, net) in sums.items():
        if net != hit - checks - audit - denom:
            raise ArithmeticError("audit cost")
        scores[key] = {
            "accuracy": Q(accuracy, mass),
            "H": Q(hit, 128 * denom),
            "checks": Q(checks, denom),
            "audit": Q(audit, denom),
            "net": Q(net, 128 * denom),
        }
    for field in ("accuracy", "net"):
        if max(r[field] for r in scores.values()) > scores["full"][field]:
            raise ArithmeticError("full information bound")
        if (
            max(scores[m][field] for m in ("mode", "ignore"))
            > scores["posterior"][field]
        ):
            raise ArithmeticError("observable input bound")
    return scores


def study():
    book = z.compile_book()
    law = list(l.population(z.RATES, n.STEPS))
    mass = 2 * len(z.RATES) * n.SCALE**n.STEPS
    rows = []
    for limit in l.SIZES:
        table = s.make_table(book, z.RATES, n.STEPS, limit, True)
        groups = organize(table, law)
        stats = ambiguity(groups)
        scores = measure(book, table, groups, mass * n.STEPS)
        check = l.score(table, law, book.evaluate, mass)
        if any(v != check[k] for k, v in scores["replay"].items()):
            raise ArithmeticError("clean replay")
        if not stats["ambiguous"] and scores["mode"] != scores["replay"]:
            raise ArithmeticError("unique target mismatch")
        rows.append({"limit": limit, **stats, "scores": scores})
    return {
        "study": "ALTAIR",
        "rows": rows,
        "common_cost": Q(n.STEPS, 128),
        "order": "Position 1 is oldest. Cells start at zero.",
        "ties": "Lower cell wins equal mass. Cause ties favor U.",
        "units": "Ambiguous mass and restoration rates average over true words and uniform edit indices. Net excludes the common calibration cost.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float))
