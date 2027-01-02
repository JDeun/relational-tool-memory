"""TOWLINE. Exact value of retaining input information for one optional check."""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb

import rtm_repair_memodaydory_bitt as b

CELLS = ("00", "01", "10", "11")
COSTS = (0, 1, 4)
KEEP = tuple(group for n in range(3) for group in combinations(range(4), n)) + (
    (0, 1, 2, 3),
)


def title(keep):
    if not keep:
        return "forecast"
    return "full" if len(keep) == 4 else "+".join(CELLS[i] for i in keep)


def terminal(z):
    """Return 32 times the weighted utility, then the response."""
    if len(z) == 2:
        return 32 * max(z), int(z[1] > z[0])

    def value(i):
        hits = 2 * z[i] + z[i ^ 1] + z[i ^ 2]
        return (8 * hits + 16 * z[i], hits, z[i], -i)

    score, _, _, index = max(map(value, range(4)))
    return score, -index


def returns(weights):
    # One branch for stop, two branches for each probe in registered order.
    a, *branches = map(terminal, weights)
    values = [a[0]]
    commands = [[a[1]]]
    for i in range(0, len(branches), 2):
        u, v = branches[i : i + 2]
        values.append(u[0] + v[0])
        commands.append([u[1], v[1]])
    return values, commands


def choices(values, penalty):
    scores = [values[0], *(x - penalty for x in values[1:])]
    best = max(scores)
    return best, tuple(i for i, x in enumerate(scores) if x == best)


def payoff(v, action):
    if len(v) == 2:
        return 32 * v[action]
    return 32 * v[action] + 8 * (v[action ^ 1] + v[action ^ 2])


def pools(cases, keep):
    groups = defaultdict(list)
    for i, (q, w) in enumerate(cases):
        groups[(w[0], tuple(q[t] for t in keep))].append(i)
    for ids in groups.values():
        if len(ids) == 1:
            yield ids, cases[ids[0]][1]
        else:
            yield (
                ids,
                [
                    tuple(map(sum, zip(*z, strict=True)))
                    for z in zip(*(cases[i][1] for i in ids), strict=True)
                ],
            )


def evaluate(modes, twice_rho, den):
    grid = tuple(b.grid(den, 4))
    assert len(grid) == comb(den + 3, 3)
    totals = {cost: {title(t): [0] * 5 for t in KEEP} for cost in COSTS}
    witnesses = {c: None for c in COSTS}
    normalizer = 0
    for s in product((0, 1), repeat=len(modes)):
        prior = b.posterior(s)
        before, probe = b.matrices(modes, s, twice_rho, prior)
        paths = ["stop", *probe]
        weights = [before, *[r for pair in probe.values() for r in pair]]
        cases = [(q, tuple(b.apply(r, q) for r in weights)) for q in grid]
        mass = 8 * sum(prior) * den
        normalizer += len(grid) * mass
        ideal = [returns(w)[0] for _, w in cases]
        for keep in KEEP:
            tag = title(keep)
            for ids, combined in pools(cases, keep):
                values, commands = returns(combined)
                for cost in COSTS:
                    fine = cost * mass
                    gain, opts = choices(values, fine * len(ids))
                    selected = opts[0]
                    perfect = fixed = realized = 0
                    examples = {}
                    for i in ids:
                        best, valid = choices(ideal[i], fine)
                        perfect += best
                        fixed += ideal[i][selected] - fine * (selected != 0)
                        q, w = cases[i]
                        start = 2 * selected - 1 if selected else 0
                        realized += sum(
                            payoff(w[start + j], a)
                            for j, a in enumerate(commands[selected])
                        ) - fine * (selected != 0)
                        if not keep and witnesses[cost] is None:
                            for earlier, other in examples.items():
                                if set(earlier).isdisjoint(valid):
                                    witnesses[cost] = {
                                        "s": s,
                                        "forecast": w[0],
                                        "mass": mass,
                                        "actions": paths,
                                        "first": {
                                            "q": cases[other][0],
                                            "choices": earlier,
                                            "gross": ideal[other],
                                        },
                                        "second": {
                                            "q": q,
                                            "choices": valid,
                                            "gross": ideal[i],
                                        },
                                    }
                                    break
                            examples[valid] = i
                    if not perfect >= fixed >= gain or realized != gain:
                        raise ArithmeticError("Invalid regret decomposition")
                    sums = totals[cost][tag]
                    for k, v in enumerate(
                        [
                            gain,
                            perfect - fixed,
                            fixed - gain,
                            len(ids) * int(selected != 0),
                            1,
                        ]
                    ):
                        sums[k] += v
    rows = []
    for cost, stats in totals.items():
        best = stats["full"][0]
        values = {}
        for key, (gain, first, last, checks, count) in stats.items():
            if gain + first + last != best:
                raise ArithmeticError("Lost probability")
            values[key] = {
                "net": str(Fraction(gain, 32 * normalizer)),
                "loss": str(Fraction(first + last, 32 * normalizer)),
                "selectionLoss": str(Fraction(first, 32 * normalizer)),
                "terminalLoss": str(Fraction(last, 32 * normalizer)),
                "checks": checks,
                "classes": count,
            }
        rows.append(
            {
                "denominator": den,
                "request": "joint" if len(modes) == 2 else "single" + str(modes[0]),
                "rho": str(Fraction(twice_rho, 2)),
                "cost": str(Fraction(cost, 32)),
                "cases": len(grid) * 2 ** len(modes),
                "values": values,
                "strictChoiceConflict": witnesses[cost],
            }
        )
    return rows


def minima(rows):
    exact = [
        keep
        for keep in KEEP
        if all(r["values"][title(keep)]["loss"] == "0" for r in rows)
    ]
    size = len(exact[0])
    if size > 2:
        return {"minimum": 3, "sets": [title(k) for k in combinations(range(4), 3)]}
    return {"minimum": size, "sets": [title(k) for k in exact if len(k) == size]}


def run():
    rows = [
        r
        for den in (8, 13)
        for modes in ((0,), (1,), (0, 1))
        for rho in range(3)
        for r in evaluate(modes, rho, den)
    ]
    return {
        "rows": rows,
        "all": minima(rows),
        "byRequest": {
            key: minima([r for r in rows if r["request"] == key])
            for key in ("single0", "single1", "joint")
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
