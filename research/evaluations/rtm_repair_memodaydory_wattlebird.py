"""WATTLEBIRD. Select tools by disagreement in two past correctness reports.

The past class has the same law under every transition. Conditioning on
it changes the denominator for current observations but does not itself
update the law probabilities. In particular the new pair is *not* a
uniform sample of the four cells after targeted selection. Only the two
new reports per selected tool count as training costs. The old pool and
the test tool's common history are already available.

Both fixed and sequential strategies optimize for a stable law. Reversal
evaluates those same decisions on test tools with keep and swap exchanged.
No test answers are fed back. Each question's paid probe is included in
its utility before subtracting the amortized cost of new training reports.
"""

import json
from fractions import Fraction as F
from functools import cache
from math import comb
from typing import NamedTuple

import rtm_repair_memodaydory_bushchat as b

CELLS = tuple(b.cells(i) for i in range(3))
DEN = tuple(sum(CELLS[0][j : j + 2]) for j in (0, 2))
FEE = 2 * b.FEE
NAMES = ("disagree", "agree")
ROOT = (0, 0, 0, 0)
LIMIT = 8
HORIZONS = (1, 1000, 10000, 100000, 1000000)


class Result(NamedTuple):
    identification: F
    same: F
    reversed: F
    disagree: F
    agree: F

    @property
    def tools(self):
        return self.disagree + self.agree

    def net(self, horizon):
        return self.same - FEE * self.tools / horizon

    def report(self, horizon):
        return {
            "map": self.identification,
            "same": self.same,
            "reversed": self.reversed,
            "tools": self.tools,
            "disagree": self.disagree,
            "agree": self.agree,
            "cost": FEE * self.tools,
            "net": self.net(horizon),
            "reversedNet": self.reversed - FEE * self.tools / horizon,
        }


@cache
def weights(counts):
    a, c, d, e = counts
    return tuple(x**a * y**c * z**d * w**e for x, y, z, w in CELLS)


@cache
def utility(plan, law):
    h, p = b.payoff(plan, law)
    return 64 * h - p


def contribution(w):
    """Unnormalized posterior-mode mass and same-plan test utilities."""
    action = b.plan(w)
    return (
        w[b.mode(w)],
        sum(x * utility(action, i) for i, x in enumerate(w)),
        sum(x * utility(action, 2 - i) for i, x in enumerate(w)),
    )


def summary(ints, den, d, a):
    correct, same, rev = ints
    return Result(
        F(correct, den),
        F(same, 64 * b.UNIT * den),
        F(rev, 64 * b.UNIT * den),
        F(d),
        F(a),
    )


@cache
def fixed(disagree, agree):
    totals = [0, 0, 0]
    mass = 0
    for u in range(disagree + 1):
        for v in range(agree + 1):
            k = comb(disagree, u) * comb(agree, v)
            w = weights((u, disagree - u, v, agree - v))
            mass += k * sum(w)
            for j, x in enumerate(contribution(w)):
                totals[j] += k * x
    den = 3 * DEN[0] ** disagree * DEN[1] ** agree
    if mass != den:
        raise ArithmeticError("conditional likelihood normalization failed")
    return summary(totals, den, disagree, agree)


def random_tools(count):
    """Integrate the random composition over its known binomial law."""
    rows = []
    for d in range(count + 1):
        prob = F(comb(count, d) * DEN[0] ** d * DEN[1] ** (count - d), b.DEN**count)
        rows.append((prob, fixed(d, count - d)))
    return average(rows)


def average(rows):
    if sum(p for p, _ in rows) != 1:
        raise ArithmeticError("incomplete branch probabilities")
    return Result(*(sum(p * result[i] for p, result in rows) for i in range(5)))


def targeted(count):
    designs = (fixed(count, 0), fixed(0, count), random_tools(count))
    out = {}
    for name, r in zip((*NAMES, "random"), designs, strict=True):
        out[name] = {
            "map": r.identification,
            "same": r.same,
            "reversed": r.reversed,
            "trainingCost": r.tools * FEE,
        }
    return out


def children(counts, kind):
    total = sum(weights(counts)) * DEN[kind]
    for j in (2 * kind, 2 * kind + 1):
        after = list(counts)
        after[j] += 1
        nxt = tuple(after)
        yield F(sum(weights(nxt)), total), nxt


def optimize(horizon, limit=LIMIT):
    """Counts include already acquired tools, so past costs cancel at a node."""

    @cache
    def visit(counts):
        w = weights(counts)
        best = summary(contribution(w), sum(w), sum(counts[:2]), sum(counts[2:]))
        first = "stop"
        if sum(counts) < limit:
            for k, kind in enumerate(NAMES):
                choice = average(
                    [(prob, visit(nxt)[1]) for prob, nxt in children(counts, k)]
                )
                if choice.net(horizon) > best.net(horizon):
                    first, best = kind, choice
        return first, best

    first, adaptive = visit(ROOT)
    visit.cache_clear()
    # Ties between fixed designs prefer fewer tools, then disagreement.
    plans = [fixed(n - a, a) for n in range(limit + 1) for a in range(n + 1)]
    preset = max(plans, key=lambda x: x.net(horizon))
    none = plans[0]
    if adaptive.net(horizon) < preset.net(horizon) or preset.net(horizon) < none.net(
        horizon
    ):
        raise ArithmeticError("sequential or fixed optimum below feasible policy")
    return {
        "first": first,
        "adaptive": adaptive.report(horizon),
        "fixed": preset.report(horizon),
        "none": none.report(horizon),
        "gainVsFixed": adaptive.net(horizon) - preset.net(horizon),
        "gainVsNone": adaptive.net(horizon) - none.net(horizon),
    }


def study():
    if any((x + y, z + w) != DEN for x, y, z, w in CELLS):
        raise ArithmeticError("past agreement depends on hidden law")
    comparison = {str(k): targeted(k) for k in (1, 4, 16, 64)}
    sequential = {str(length): optimize(length) for length in HORIZONS}
    return {
        "summary": {
            "selection": comparison,
            "horizons": {
                k: {
                    "first": v["first"],
                    "tools": v["adaptive"]["tools"],
                    "net": v["adaptive"]["net"],
                    "gainVsFixed": v["gainVsFixed"],
                    "gainVsNone": v["gainVsNone"],
                }
                for k, v in sequential.items()
            },
        },
        "horizons": sequential,
        "newCostPerTool": FEE,
        "currentAgreement": {
            name: [F(row[2 * k + 1], DEN[k]) for row in CELLS]
            for k, name in enumerate(NAMES)
        },
        "lawOrder": b.LAWS,
        "note": (
            "Selection utilities already subtract test probes. Training cost is separate until "
            "a horizon is specified. Net and reversedNet also subtract two new reports per tool "
            "amortized over that horizon. Reversal holds training and decisions fixed. "
            "Random samples tools uniformly from the original pool, not classes uniformly. "
            "Fixed ties prefer fewer tools, then more past disagreements."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
        )
    )
