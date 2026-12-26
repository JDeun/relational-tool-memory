"""TUNGSTEN. Check whether the choice to read already determines the answer."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_tin as t

DELTAS = tuple(Q(i, 4) for i in range(5))
GRID = tuple(Q(i, 64) for i in range(65))
BITS = (0, 1)


def terms(m, b, h, hidden):
    if hidden:
        return abs(2 * m - 1) / 2, h / 2
    return (1 - 2 * b) * (2 * m - 1), h


def terminals(case, tree, path=()):
    if not sum(case[path]):
        return
    if tree in BITS:
        yield path, tree, case[path]
        return
    action, left, right = tree
    for y, child in enumerate((left, right)):
        yield from terminals(case, child, path + ((action, y),))


def delta_hit(b, answer, p):
    """Difference in success probabilities under P(true answer=1)=p."""

    def hit(bit):
        return p if bit else 1 - p

    return hit(answer) - hit(b)


def check(law, m, b, h, c, hidden):
    gain, harm = terms(m, b, h, hidden)
    value, policy = law.plan(gain, harm, c)
    if hidden and any(
        law.plan(*terms(u, r, h, True), c)[1] != policy
        for u, r in product((m, 1 - m), BITS)
    ):
        raise ArithmeticError("sign-dependent policy")
    # Average across orientation before comparing to the planner's value.
    options = (m, 1 - m) if hidden else (m,)
    base_p = (1 + h if b else 1 - h) / 2
    total = Counter(
        conditions=1,
        roots=len(policy),
        leaves=0,
        read=0,
        same=0,
        opposite=0,
        zero_leaves=0,
        zero_read=0,
        nonpositive_read=0,
        mass=0,
        net=Q(),
        flip_net=Q(),
        read_mass=Q(),
        change_mass=Q(),
    )
    for case, tree in zip(law.cases, policy, strict=True):
        for path, read, (n0, n1) in terminals(case, tree):
            total["leaves"] += 1
            total["mass"] += n0 + n1
            if m == Q(1, 2):
                total["zero_leaves"] += 1
                total["zero_read"] += read
            fee = sum(t.COST[tag] for tag, _ in path) * c * (n0 + n1)
            total["net"] -= fee
            total["flip_net"] -= fee
            if not read:
                continue
            total["read"] += 1
            total["read_mass"] += n0 + n1
            total["nonpositive_read"] += int(gain <= 0)
            for p in options:
                answer = int(p >= Q(1, 2))
                total["same" if answer == b else "opposite"] += 1
                total["change_mass"] += Q((answer != b) * (n0 + n1), len(options))
                for key, z in (("net", answer), ("flip_net", 1 - b)):
                    total[key] += (
                        n0 * delta_hit(b, z, base_p) + n1 * delta_hit(b, z, p)
                    ) / len(options)
    if total.pop("mass") != law.scale:
        raise ArithmeticError("incomplete terminals")
    for field in ("net", "flip_net", "read_mass", "change_mass"):
        total[field] = Q(total[field], law.scale)
    if total["net"] != value or total["nonpositive_read"] or total["zero_read"]:
        raise ArithmeticError("answer value mismatch")
    if hidden:
        if (
            total["same"] != total["opposite"]
            or total["read_mass"] != 2 * total["change_mass"]
        ):
            raise ArithmeticError("unbalanced directions")
    elif total["same"] or total["net"] != total["flip_net"]:
        raise ArithmeticError("signed read failed to flip")
    return total


def report(totals):
    output = dict(totals)
    for key in ("net", "flip_net", "read_mass", "change_mass"):
        output[key] /= totals["conditions"]
    return output


def study():
    totals = {"signed": Counter(), "hidden": Counter()}
    rows = []
    for shift in DELTAS:
        law = t.Law(shift=shift)
        for h, c in product(t.H, t.C):
            row = {"delta": shift, "h": h, "c": c}
            for key, acc in totals.items():
                group = Counter()
                for m, b in product(GRID, BITS):
                    group.update(check(law, m, b, h, c, key == "hidden"))
                acc.update(group)
                row[key] = report(group)
            rows.append(row)
    return {"rows": rows, **{k: report(a) for k, a in totals.items()}}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, allow_nan=False))
