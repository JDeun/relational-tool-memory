"""MOONDIAL. Minimum fixed-width codes for policy signatures and one-bin edits."""

import json
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import comb, prod

import rtm_repair_memodaydory_sundial as su

QS = tuple(Fraction(i, 4) for i in range(5))


def policy(tree, weights, q):
    """Return only reachable decisions. Every observed bit has positive mass."""

    def visit(node, depth):
        stops, branches = node
        # SUNDIAL includes the whole path probability and costs in row[3].
        values = [
            sum(w * row[3] for w, row in zip(weights, scores, strict=True))
            for scores in stops
        ]
        refused = max(values)
        answer = str(values.index(refused))
        best, action = refused, answer
        if depth == 1 and q == 0:
            return best, action
        for channel, (left, right) in zip(("Z", "E"), branches):
            a, zero = visit(left, depth + 1)
            b, one = visit(right, depth + 1)
            if a + b > best:  # stop, Z, E on ties
                best, action = a + b, f"{channel}({zero},{one})"
        if depth == 1 and q != 1:
            return refused + q * (best - refused), f"permit({answer},{action})"
        return best, action

    return visit(tree, 0)[1]


def histories(n, bins):
    """Posterior weights omit factors common to all three sigma values."""
    labels = range(len(bins))
    for sample in combinations_with_replacement(labels, n):
        counts = tuple(sample.count(i) for i in labels)
        yield (
            counts,
            tuple(prod(bins[i]["masses"][s] for i in sample) for s in range(3)),
        )


def edits(counts):
    """Each feasible replacement once per histogram. Same-bin edits are identity."""
    for hist in counts:
        for old, count in enumerate(hist):
            if count:
                for new in range(len(hist)):
                    if new != old:
                        changed = list(hist)
                        changed[old] -= 1
                        changed[new] += 1
                        yield hist, old, new, tuple(changed)


def summarize(plans, replacements, queries):
    """Distinct signatures require distinct codes, and class indices suffice."""
    signatures = {
        hist: tuple(table[key] for key in queries) for hist, table in plans.items()
    }
    sizes = Counter(signatures.values())
    # Keep one source and target histogram per distinct target signature.
    transitions = {}
    for hist, old, new, changed in replacements:
        key = signatures[hist], old, new
        targets = transitions.setdefault(key, {})
        targets.setdefault(signatures[changed], (hist, changed))
    conflicts = 0
    example = None
    # Even unused bit patterns may refine a signature. A single legal edit
    # with k outcomes forces at least k codes inside this particular group.
    needed = dict.fromkeys(sizes, 1)
    for (before, old, new), targets in transitions.items():
        needed[before] = max(needed[before], len(targets))
        if len(targets) < 2:
            continue
        conflicts += 1
        if example is None:
            a, b = list(targets)[:2]
            i = next(i for i in range(len(queries)) if a[i] != b[i])
            example = {
                "old_bin": old,
                "new_bin": new,
                "before": dict(zip(queries, before, strict=True)),
                "distinguishing_query": queries[i],
                "cases": [
                    {
                        "histogram": targets[s][0],
                        "edited": targets[s][1],
                        "after": s[i],
                    }
                    for s in (a, b)
                ],
            }
    return {
        "groups": len(sizes),
        "bits": (len(sizes) - 1).bit_length(),
        "group_sizes": sorted(sizes.values()),
        "edit_keys": len(transitions),
        "conflicting_keys": conflicts,
        "signature_updatable": conflicts == 0,
        "one_edit_codes_lower_bound": sum(needed.values()),
        "one_edit_bits_lower_bound": (sum(needed.values()) - 1).bit_length(),
        "example": example,
    }


def study():
    bins = su.past_bins()
    trees = {kind: su.tree(kind) for kind in su.KINDS}
    plans = {
        hist: {
            f"{kind}@{q}": policy(trees[kind], weights, q)
            for kind, q in product(su.KINDS, QS)
        }
        for hist, weights in histories(8, bins)
    }
    replacements = list(edits(plans))
    # Each ordered old/new pair leaves seven tools free among the six bins.
    if len(plans) != comb(13, 5) or len(replacements) != 6 * 5 * comb(12, 5):
        raise ArithmeticError("incomplete histogram or replacement enumeration")
    rows = []
    for q in (*QS, "common"):
        for kind in (*su.KINDS, "all"):
            qs = QS if q == "common" else (q,)
            kinds = su.KINDS if kind == "all" else (kind,)
            queries = [f"{k}@{p}" for k, p in product(kinds, qs)]
            rows.append(
                {
                    "q": str(q),
                    "kind": kind,
                    **summarize(plans, replacements, queries),
                }
            )
    return {
        "study": "MOONDIAL",
        "n": 8,
        "histograms": len(plans),
        "bins": [[b["equal_F"], b["E_sum"]] for b in bins],
        "bin_order": "zero-based [equal_F, E_sum]",
        "q_values": list(map(str, QS)),
        "policy_format": "Z(bit0,bit1), E(bit0,bit1), permit(denied,granted). "
        "Leaves are answers, joint encoded as 2*F+Z.",
        "signature": "Policies by kind@q. all includes all requests, common all q.",
        "edits": len(replacements),
        "edit_key": "Original signature, occupied old bin, distinct new bin.",
        "one_edit_bound": "Sum over original signatures of the largest number "
        "of distinct resulting signatures for any one feasible edit, at least "
        "one per original signature.",
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, indent=2))
