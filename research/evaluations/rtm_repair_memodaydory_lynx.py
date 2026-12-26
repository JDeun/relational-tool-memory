"""LYNX. Exact finite-horizon tool allocation with per-switch costs."""

import json
from fractions import Fraction
from functools import cache
from itertools import pairwise, product

WORLD = tuple(product((-1, 1), repeat=3))
UNIFORM = (1,) * 8
SIGNS = tuple((a, b, a * b, s) for a, b, s in WORLD)
SIGNALS = tuple(
    (6 * a + s, 5 * b - 2 * s, 6 * s, 4 * a * b + 3 * s) for a, b, s in WORLD
)
HORIZON = 5
COSTS = (0, 4, 16)
ARMS = range(4)


def step(w, arm, sign):
    """Weights in units of 1 / (8 * 16**number_of_reads)."""
    return tuple(v * (8 + sign * row[arm]) for v, row in zip(w, SIGNALS, strict=True))


def reward(w, kind):
    """Maximal success mass in units of 1/128 per unnormalized weight."""
    if kind == "state":
        return 128 * max(w)
    if kind not in ("optimal", "source", "one"):
        raise ValueError("unknown objective")
    coeff = (0, 0, 0, 8) if kind == "source" else (2, 1, 5, 0)
    total = sum(w)
    out = 0
    for j, c in enumerate(coeff):
        if c:
            hit = sum(v for v, t in zip(w, SIGNS, strict=True) if t[j] == 1)
            out += 16 * c * max(hit, total - hit)
    return out


def fee(last, arm, switch):
    return 1 + switch * int(last is not None and arm != last)


def optimize(kind, switch, horizon):
    """Evaluate past observations only. Scale early leaves to the full sample space."""

    @cache
    def solve(w, last, left):
        scale = 16**left
        here = reward(w, kind) * scale
        save = None
        if left:
            for arm in ARMS:
                obs = tuple(step(w, arm, s) for s in (-1, 1))
                price = fee(last, arm, switch) * sum(w) * scale
                if kind == "one":
                    # Pick by one-step value, then repeat on the realized branch.
                    value = sum(reward(u, kind) for u in obs) * (scale // 16) - price
                    if value > here:
                        here, save = value, arm
                else:
                    (lo, l), (hi, r) = (solve(u, arm, left - 1) for u in obs)
                    if lo + hi - price > here:
                        here, save = lo + hi - price, (arm, l, r)
            if kind == "one" and save is not None:
                arm = save
                (lo, l), (hi, r) = (
                    solve(step(w, arm, s), arm, left - 1) for s in (-1, 1)
                )
                here = lo + hi - fee(last, arm, switch) * sum(w) * scale
                save = (arm, l, r)
        return here, save

    ans = solve(UNIFORM, None, horizon)
    solve.cache_clear()
    return ans


def schedule(seq):
    if not seq:
        return None
    rest = schedule(seq[1:])
    return seq[0], rest, rest


def grade(tree, switch, horizon, kind="optimal"):
    def visit(node, w, last, left):
        if node is None:
            return reward(w, kind) * 16**left
        if not left:
            raise ValueError("budget exceeded")
        arm, l, r = node
        return (
            visit(l, step(w, arm, -1), arm, left - 1)
            + visit(r, step(w, arm, 1), arm, left - 1)
            - fee(last, arm, switch) * sum(w) * 16**left
        )

    return visit(tree, UNIFORM, None, horizon)


def fixed(switch, horizon):
    # The distribution of sufficient statistics ignores probe order, but the
    # cost of the changes still depends on it.
    base = 8 * 16**horizon

    @cache
    def net(seq):
        return grade(schedule(seq), 0, horizon)

    best, chosen = net(()), ()
    n = 0
    for count in range(horizon + 1):
        for seq in product(ARMS, repeat=count):
            n += 1
            changes = sum(a != b for a, b in pairwise(seq))
            val = net(tuple(sorted(seq))) - switch * changes * base
            if val > best:
                best, chosen = val, seq
    if best != grade(schedule(chosen), switch, horizon):
        raise ArithmeticError("invalid fixed order")
    return schedule(chosen), n


def plans(switch, horizon):
    scale = 128 * 8 * 16**horizon
    fixed_tree, count = fixed(switch, horizon)
    trees = {"fixed": fixed_tree, "none": None}
    for kind in ("optimal", "one", "source", "state"):
        val, tree = optimize(kind, switch, horizon)
        if val != grade(tree, switch, horizon, kind):
            raise ArithmeticError("inconsistent objective")
        trees[kind] = tree
    return {
        k: {"tree": v, "net": str(Fraction(grade(v, switch, horizon), scale))}
        for k, v in trees.items()
    }, count


def evaluate():
    out = {}
    for c in COSTS:
        out[str(c)], n = plans(c, HORIZON)
        if n != 1365:
            raise ArithmeticError("incomplete schedules")
    return {"plans": out, "horizon": HORIZON, "schedules": n, "switch_unit": "1/128"}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, separators=(",", ":")))
