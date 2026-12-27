"""CRAYFISH. Price an optional reference on the same calibration tool.

The signed moments of X,Y,XY are 27 UV/128, 9 V/32, 243 U/1024.
An X-only transcript, including adaptive stopping, has the same probability
at (U,V) and (-U,-V). Under the uniform prior U remains balanced. Therefore
any positive expenditure on X alone loses to stopping. A paired measurement
distinguishes U in the population by cancelling the common G in XY.

With no prediction feedback, a posterior mean m for U gives hit probability
1/2 + 3 rho_k |m|/8 for the kth new F. The effective future weight is the
sum of the correlations rho_k, equal to n or 1-2^(-n). Only this sum scales
the benefit of further calibration, while its price stays fixed.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import gcd, prod

SIGNS = (1, -1)
WORLDS = tuple(product(SIGNS, repeat=2))
PRIOR = (1, 1, 1, 1)
FEE = Q(2, 64)
MAX_TOOLS = 4
DEN = 4096
HORIZONS = (1, 4, 16, 64)
MODES = ("none", "X_only", "pairs", "adaptive", "four_pairs", "four_X", "Y_or_stop")


def emission(u, v, x, y):
    """Probability numerator with denominator 4096; None marginalizes Y."""
    if y is None:
        return 2048 + 432 * u * v * x
    return 1024 + 216 * u * v * x + 288 * v * y + 243 * u * x * y


def latent_channels():
    """Independent enumeration of F,G and four raw errors for one tool."""
    rows = []
    for u, v in WORLDS:
        counts = Counter()
        for f, g, a, b, c, d in product(SIGNS, repeat=6):
            weight = (7 if f == u else 1) * (3 if g == v else 1)
            weight *= prod(7 if e > 0 else 1 for e in (a, b, c, d))
            x, y = f * g * a * b, g * c * d
            counts[x, y] += weight
            counts[x, None] += weight
        row = {}
        for (x, y), weight in counts.items():
            mass = Q(weight, 8 * 4 * 8**4)
            if mass != Q(emission(u, v, x, y), DEN):
                raise ArithmeticError("paired channel")
            row[x, y] = int(DEN * mass)
        if sum(row[x, None] for x in SIGNS) != DEN:
            raise ArithmeticError("X mass")
        rows.append(row)
    return rows


def branch(state, x, y=None):
    mass = tuple(
        w * emission(u, v, x, y) for w, (u, v) in zip(state, WORLDS, strict=True)
    )
    scale = gcd(*mass)
    return sum(mass), tuple(w // scale for w in mass)


def terminal(state, n, exposure):
    total = sum(state)
    bias = sum(u * w for w, (u, _) in zip(state, WORLDS, strict=True))
    return Q(n, 2) + Q(3 * abs(bias), 8 * total) * exposure, 1 if bias >= 0 else -1


def solve(n, exposure, mode):
    """Tree leaves are predictions. Each X branch buys Y or passes it up.

    The joint X,Y likelihood starts again from the pre-tool belief, preserving
    the shared G. Passing up Y still allows a new tool under 'adaptive'.
    """
    if mode not in MODES:
        raise ValueError("unknown policy")

    @cache
    def visit(state, left):
        stop = terminal(state, n, exposure)
        if not left or mode == "none":
            return stop
        total = DEN * sum(state)
        examine = -FEE
        children = []
        for x in SIGNS:
            mx, sx = branch(state, x)
            if mode in ("X_only", "four_X", "adaptive"):
                skip = visit(sx, left - 1)
            else:
                skip = terminal(sx, n, exposure)
            chosen = (False, skip[1])
            value = skip[0]
            if mode not in ("X_only", "four_X"):
                buy = -FEE
                after = []
                check = 0
                for y in SIGNS:
                    mxy, sxy = branch(state, x, y)
                    score, child = visit(sxy, left - 1)
                    check += mxy
                    buy += Q(mxy, mx) * score
                    after.append(child)
                if check != mx:
                    raise ArithmeticError("Y conditional mass")
                if mode in ("pairs", "four_pairs") or buy > value:
                    value, chosen = buy, (True, *after)
            examine += Q(mx, total) * value
            children.append(chosen)
        if mode not in ("four_pairs", "four_X") and examine <= stop[0]:
            return stop
        return examine, tuple(children)

    return visit(PRIOR, MAX_TOOLS)


def leaves(tree, history=()):
    if isinstance(tree, int):
        yield history, tree
        return
    for x, child in zip(SIGNS, tree, strict=True):
        if child[0]:
            for y, sub in zip(SIGNS, child[1:], strict=True):
                yield from leaves(sub, history + ((x, y),))
        else:
            yield from leaves(child[1], history + ((x, None),))


def evaluate(tree, channels, correlations):
    """Score a frozen policy under each latent environment, then integrate."""
    den = len(WORLDS) * DEN**MAX_TOOLS
    total = correct = 0
    calls = Counter()
    x_at = [0] * MAX_TOOLS
    y_at = [0] * MAX_TOOLS
    skip_then_continue = 0
    for history, pick in leaves(tree):
        mass = 0
        for (u, _), law in zip(WORLDS, channels, strict=True):
            w = prod(law[event] for event in history) * DEN ** (
                MAX_TOOLS - len(history)
            )
            correct += w * (u == pick)
            mass += w
        total += mass
        nx = len(history)
        ny = sum(y is not None for _, y in history)
        calls[nx, ny] += mass
        for i, (_, y) in enumerate(history):
            x_at[i] += mass
            y_at[i] += mass * (y is not None)
        skip_then_continue += mass * any(y is None for _, y in history[:-1])
    if total != den:
        raise ArithmeticError("path mass")
    hit_u = Q(correct, den)
    hits = sum(Q(1, 2) + Q(3, 8) * rho * (2 * hit_u - 1) for rho in correlations)
    x_count, y_count = Q(sum(x_at), den), Q(sum(y_at), den)
    cost = FEE * (x_count + y_count)
    return {
        "hits": hits,
        "cost": cost,
        "net": hits - cost,
        "U_accuracy": hit_u,
        "X": x_count,
        "Y": y_count,
        "commands": 2 * (x_count + y_count),
        "purchase_distribution": [
            [x, y, Q(m, den)] for (x, y), m in sorted(calls.items())
        ],
        "X_by_tool": [Q(m, den) for m in x_at],
        "Y_by_tool": [Q(m, den) for m in y_at],
        "continue_after_skipped_Y": Q(skip_then_continue, den),
        "first_Y_given_X": None if isinstance(tree, int) else [b[0] for b in tree],
    }


def scenario(n, decay, channels):
    correlations = tuple(Q(1, 2**k if decay else 1) for k in range(1, n + 1))
    exposure = sum(correlations)
    if exposure != (1 - Q(1, 2**n) if decay else n):
        raise ArithmeticError("future exposure")
    rows = {}
    for name in MODES:
        value, tree = solve(n, exposure, name)
        row = evaluate(tree, channels, correlations)
        if row["net"] != value:
            raise ArithmeticError("Bellman versus latent path evaluation")
        rows[name] = row
    for name, row in rows.items():
        row["loss"] = rows["adaptive"]["net"] - row["net"]
        if row["loss"] < 0:
            raise ArithmeticError("adaptive ceiling")
        if name in ("X_only", "four_X") and row["U_accuracy"] != Q(1, 2):
            raise ArithmeticError("X-only identification")
    return {"future": n, "exposure": exposure, "policies": rows}


def study():
    channels = latent_channels()
    return {
        "fixed": [scenario(n, False, channels) for n in HORIZONS],
        "decay": [scenario(n, True, channels) for n in HORIZONS],
        "cost_per_aggregate": FEE,
        "proof": __doc__,
        "scope": "Each X or Y requires two primitive reads. Purchase rows are [X count,Y count,probability]. First Y decisions are ordered X positive, negative. X_only and pairs choose when to stop; four_X and four_pairs are compulsory. Adaptive may continue after declining Y. Y_or_stop forbids that continuation. Exact ties skip the optional purchase and positive wins sign ties.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )
