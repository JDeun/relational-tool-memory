"""MINNOWTAIL. Exact policy memory for a single committed two-signal decision.

A policy is ranked before folding the original verdict into its output bits.
The first observation is mandatory if the second is requested. A second
call with identical replies 00 or 11 can be removed. For common signal
marginals this improves every endpoint by cost times the branch mass.
At zero mass the shorter branch is lexicographically earlier (also when
followed by '/', which sorts before '0' and '1'). The same argument sets
any unreachable branch to 0. A reachable branch with one possible reply
never needs a second call. Two equal single leaves reduce to immediate
stop. Thus restricting the search to 16 rows preserves the complete rank
winner for any positive cost, including incomplete support and maximin
over endpoints. It need not preserve the set of *all* maximizers.

For a fixed support at the registered cost take uniform mass on reachable
pairs and deterministic targets. Any mistake costs at least 1/4, more
than two calls. Hence the cheapest exact interpolation, with lexical ties
resolved on the original rows, realizes every needed winner on that
support. At full support this witnesses every one of the 16 rows.

At each known stage the required code distinguishes every distinct
remaining input -> (reply, additional calls) map. Merging different maps
loses a reply or a call count for some continuation. Sorted map indices
attain the resulting fixed-length lower bound. Stages and calls already
made are external. No source evidence, correction log or decoder is priced.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product

BIT = (0, 1)
PAIRS = tuple(product(BIT, repeat=2))
LEAVES = ("0", "1")
BRANCHES = ("0", "1", "00", "01", "10", "11")
ROWS = LEAVES + tuple(x + "/" + y for x, y in product(BRANCHES, repeat=2))
COST = Q(1, 64)


def compact(row):
    if row in LEAVES:
        return row
    a, b = (s[0] if len(set(s)) == 1 else s for s in row.split("/"))
    return a if a == b and len(a) == 1 else a + "/" + b


SMALL = tuple(r for r in ROWS if r == compact(r))


def reply(row, x, y):
    if row in LEAVES:
        return int(row), 0
    s = row.split("/")[x]
    return (int(s), 1) if len(s) == 1 else (int(s[y]), 2)


def fold(row, base):
    return row.translate(str.maketrans("01", "10")) if base else row


def width(n):
    return (n - 1).bit_length() if n else 0


def memory(rows):
    """Code by sorted residual maps. Preserve answers even off support."""
    roots = sorted({fold(r, b) for r, b in product(rows, BIT)})
    branches = sorted({s for r in roots if r not in LEAVES for s in r.split("/")})
    ends = sorted({bit for s in branches if len(s) == 2 for bit in s})
    maps = {tuple(reply(r, x, y) for x, y in PAIRS) for r in roots}
    suffixes = {
        tuple((s[min(y, len(s) - 1)], len(s) - 1) for y in BIT) for s in branches
    }
    if len(maps) != len(roots) or len(suffixes) != len(branches):
        raise ArithmeticError("distinct codes have identical continuations")
    checks = 0
    for r, b, (x, y) in product(rows, BIT, PAIRS):
        original, calls = reply(r, x, y)
        root = roots[roots.index(fold(r, b))]
        if root in LEAVES:
            result = int(root), 0
        else:
            branch = branches[branches.index(root.split("/")[x])]
            if len(branch) == 1:
                result = int(branch), 1
            else:
                result = int(ends[ends.index(branch[y])]), 2
        if result != (original ^ b, calls):
            raise ArithmeticError("fold or residual decoding changed behavior")
        checks += 1
    categories = Counter()
    for r in roots:
        if r in LEAVES:
            categories["stop"] += 1
        else:
            ask = tuple(len(s) == 2 for s in r.split("/"))
            categories[
                ("first_only", "second_if_1", "second_if_0", "second_both")[
                    2 * ask[0] + ask[1]
                ]
            ] += 1
    sizes = [len(roots), len(branches), len(ends)]
    return {
        "states": sizes,
        "bits": list(map(width, sizes)),
        "routes": categories,
        "decodings": checks,
        "continuing_only_states": [
            sum(len(x) > 1 for x in roots),
            sum(len(x) == 2 for x in branches),
        ],
    }


ACTIONS = {r: tuple(reply(r, x, y) for x, y in PAIRS) for r in ROWS}


def ranks(masses, success, cost):
    """Success holds per-pair integer mass of label 1 for each endpoint."""
    result = {}
    for row, action in ACTIONS.items():
        calls = sum(m * n for m, (_, n) in zip(masses, action, strict=True))
        hits = min(
            sum(
                z if bit else m - z
                for (bit, _), m, z in zip(action, masses, one, strict=True)
            )
            for one in success
        )
        # Multiply both net value and expected calls by common denominators.
        result[row] = (calls * cost.numerator - hits * cost.denominator, calls, row)
    return result


def support_audit():
    groups = []
    all_winners = set()
    for masses in product(BIT, repeat=4):
        if not any(masses):
            continue
        winners = set()
        for labels in product(*(range(m + 1) for m in masses)):
            table = ranks(masses, (labels,), COST)
            winners.add(min(ROWS, key=table.get))
        all_winners.update(winners)
        # On each active branch two constants, plus the two nonconstant
        # replies if both second signals can occur. The immediate stops
        # replace the two globally constant assignments.
        sizes = [sum(masses[:2]), sum(masses[2:])]
        expected = 1 << sum(sizes)
        if len(winners) != expected or not winners.issubset(SMALL):
            raise ArithmeticError("support winner count")
        info = memory(sorted(winners))
        groups.append(
            {
                "mask": "".join(map(str, masses)),
                "winners": len(winners),
                "folded_states": info["states"],
                "folded_bits": info["bits"],
            }
        )
    if all_winners != set(SMALL):
        raise ArithmeticError("missing witness")
    return groups


def masses_of(total, length=4):
    if length == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for suffix in masses_of(total - first, length - 1):
            yield (first, *suffix)


def audit(limit, cost):
    """All one-law and unordered two-law problems with a common marginal."""
    groups = {}
    witness = None
    for total in range(1, limit + 1):
        for masses in masses_of(total):
            full = all(masses)
            laws = product(*(range(m + 1) for m in masses))
            tables = [(law, ranks(masses, (law,), cost)) for law in laws]
            for (law, left), (_, right) in combinations_with_replacement(tables, 2):
                key = ("full" if full else "partial") + (
                    "_single" if left is right else "_pair"
                )
                counts = groups.setdefault(key, Counter())
                # Worst endpoint has larger negative net value. The remaining
                # two rank components are shared by the endpoints.
                table = (
                    left if left is right else {r: max(left[r], right[r]) for r in ROWS}
                )
                win = min(ROWS, key=table.get)
                if min(SMALL, key=table.get) != win:
                    raise ArithmeticError("value or tie rule changed")
                best = table[win][:2]
                tied = [r for r in ROWS if table[r][:2] == best]
                counts["checked"] += 1
                counts["net_and_calls_tied"] += int(len(tied) > 1)
                extra = any(r not in SMALL for r in tied)
                if full and extra:
                    raise ArithmeticError("dominated rows tied on full support")
                counts["removed_tied_rows_present"] += int(extra)
                # Complement the verdict. Retie the same maximizers after
                # folding instead of committing to the original winner.
                chosen = fold(win, 1)
                retied = min(fold(r, 1) for r in tied)
                if chosen != retied:
                    counts["premature_fold_changes_policy"] += 1
                    off_support = all(
                        not m or a == b
                        for m, a, b in zip(
                            masses, ACTIONS[chosen], ACTIONS[retied], strict=True
                        )
                    )
                    counts["changes_only_off_support"] += int(off_support)
                    if witness is None and off_support and extra and left is right:
                        witness = {
                            "masses": masses,
                            "label_one_masses": law,
                            "original": win,
                            "committed_then_folded": chosen,
                            "retied_after_fold": retied,
                            "net": str(Q(-best[0], total * cost.denominator)),
                            "expected_calls": str(Q(best[1], total)),
                        }
    return {
        "max_total_mass": limit,
        "cost": str(cost),
        "groups": groups,
        "off_support_example": witness,
    }


def study():
    return {
        "study": "MINNOWTAIL",
        "stage_order": ["before", "after_first", "after_second"],
        "all": memory(ROWS),
        "positive_cost": memory(SMALL),
        "support_masks": support_audit(),
        "mask_order": ["00", "01", "10", "11"],
        "audits": [audit(6, COST), audit(4, Q(1, 4))],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False, separators=(",", ":")))
