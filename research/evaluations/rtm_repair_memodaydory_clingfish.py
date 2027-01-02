"""CLINGFISH. Exact lookahead for inspection of a noisy eight-cell table."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations_with_replacement, product
from math import prod
from typing import NamedTuple

CELLS = tuple(range(8))
INPUTS = tuple(product((-1, 1), repeat=2))
WIRES = tuple(product((0, 1), repeat=3))
OLD = tuple(
    tuple(
        v for pair in INPUTS for v in ((1 - 2 * a) * pair[r], (1 - 2 * b) * pair[1 - r])
    )
    for r, a, b in WIRES
)
POS = tuple(tuple(i for i, t in enumerate(OLD) if t[j] == 1) for j in CELLS)
FEES = (Q(), Q(1, 128), Q(1, 32))
STOP = -1


class Mass(NamedTuple):
    total: int
    hits: int


@cache
def terminal(history):
    """Prior weights with common denominator 8*36*256, and 8 per observation.

    A history is a sorted tuple of events 2*cell + indicator(positive).
    hits sums the best mass over eight queries. Divide by 8*total.
    """
    counts = [0] * 16
    known = [7 * 256 * i for i in range(1, 9)]
    for event in history:
        counts[event] += 1
        j, bit = divmod(event, 2)
        for i in range(8):
            if (OLD[i][j] > 0) == bit:
                known[i] *= 7
    pos = [7 ** counts[2 * j + 1] for j in CELLS]
    both = [pos[j] + 7 ** counts[2 * j] for j in CELLS]
    free = 36 * prod(both)
    total = sum(known) + free
    hits = 0
    for j in CELLS:
        positive = (free // both[j]) * pos[j] + sum(known[i] for i in POS[j])
        hits += max(positive, total - positive)
    return Mass(total, hits)


@cache
def children(history):
    base = terminal(history)
    out = []
    for i in CELLS:
        pair = tuple(tuple(sorted((*history, 2 * i + bit))) for bit in (0, 1))
        if sum(terminal(path).total for path in pair) != 8 * base.total:
            raise ArithmeticError("both replies must restore the prior mass")
        out.append(pair)
    return tuple(out)


@cache
def next_hits(history):
    return tuple(
        sum(terminal(path).hits for path in pair) for pair in children(history)
    )


class Plan(NamedTuple):
    tree: tuple
    hits: int
    calls: int

    def utility(self, fee):
        return self.hits * fee.denominator - self.calls * fee.numerator


def best(plans, fee):
    # Lexicographic -1 (stop), then ascending cell number at each decision.
    return min(plans, key=lambda a: (-a.utility(fee), a.tree))


def continuation(path, fee, forced):
    # Branch units already include the unconditional probability of reaching
    # the first response. The query itself is not revealed to this choice.
    state = terminal(path)
    hits = next_hits(path)
    i = max(CELLS, key=hits.__getitem__)
    calls = 64 * state.total
    if (
        not forced
        and (hits[i] - 8 * state.hits) * fee.denominator <= calls * fee.numerator
    ):
        return STOP, 8 * state.hits, 0
    return i, hits[i], calls


def evaluate(history, fee):
    # Joint integer denominator for terminal accuracy and expected probes:
    # eight future query cells and two independent possible 1/8 noise draws.
    base = terminal(history)
    den = 512 * base.total
    stop = Plan((STOP, STOP, STOP), 64 * base.hits, 0)
    once = [Plan((i, STOP, STOP), 8 * h, den) for i, h in enumerate(next_hits(history))]
    adaptive = []
    forced = []
    fixed = []
    for i, (left, right) in enumerate(children(history)):
        for required, plans in ((False, adaptive), (True, forced)):
            a, x, c = continuation(left, fee, required)
            b, y, d = continuation(right, fee, required)
            plans.append(Plan((i, a, b), x + y, den + c + d))
        x, y = next_hits(left), next_hits(right)
        fixed.extend(Plan((i, j, j), x[j] + y[j], 2 * den) for j in CELLS)
    single = best([stop, *once], fee)
    greedy = stop if single.tree[0] == STOP else adaptive[single.tree[0]]
    optimum = best([stop, *adaptive], fee)
    adaptive_two = best(forced, fee)
    fixed_two = best(fixed, fee)

    def utility(plan):
        return plan.utility(fee)

    if not (
        utility(optimum) >= utility(greedy) >= utility(single) >= utility(stop)
        and utility(optimum) >= utility(adaptive_two) >= utility(fixed_two)
        and adaptive_two.calls == fixed_two.calls == 2 * den
    ):
        raise ArithmeticError("nested policy inequalities failed")
    first_sets = {
        "one": [a.tree[0] for a in [stop, *once] if utility(a) == utility(single)],
        "adaptive": [
            a.tree[0] for a in [stop, *adaptive] if utility(a) == utility(optimum)
        ],
    }
    compatible = max(
        utility(a) for a in [stop, *adaptive] if a.tree[0] in first_sets["one"]
    )
    scale = den * fee.denominator
    loss = Q(utility(optimum) - utility(greedy), scale)
    unavoidable = Q(utility(optimum) - compatible, scale)
    forced_gain = Q(adaptive_two.hits - fixed_two.hits, den)
    gross = Q(max(a.hits for a in once) - stop.hits, den)
    first_margin = gross - fee
    started = optimum.tree[0] != STOP
    changed = first_margin > 0 and single.tree[0] != optimum.tree[0]
    if (
        gross < 0
        or loss < unavoidable
        or (unavoidable > 0)
        != set(first_sets["one"]).isdisjoint(first_sets["adaptive"])
    ):
        raise ArithmeticError("initial action comparison")
    return {
        "history": history,
        "denominator": den,
        "first_sets": first_sets,
        "plans": {
            "stop": stop,
            "one": single,
            "greedy": greedy,
            "adaptive": optimum,
            "fixed_two": fixed_two,
            "adaptive_two": adaptive_two,
        },
        "gross": gross,
        "first_margin": first_margin,
        "loss": loss,
        "unavoidable": unavoidable,
        "forced_gain": forced_gain,
        "flags": {
            "zero_gross": gross == 0,
            "zero_gross_but_start": gross == 0 and started,
            "zero_net_but_start": first_margin == 0 and started,
            "negative_net_but_start": first_margin < 0 and started,
            "nonpositive_net_but_start": first_margin <= 0 and started,
            "profitable_changed_first": changed,
            "profitable_changed_with_loss": changed and loss > 0,
            "profitable_disjoint": first_margin > 0 and unavoidable > 0,
            "greedy_loss": loss > 0,
            "strict_even_best_tie": unavoidable > 0,
            "forced_gain": forced_gain > 0,
            "forced_different": adaptive_two.tree[1] != adaptive_two.tree[2],
        },
    }


def example(row, fee):
    den = row["denominator"]

    def show(plan):
        return {
            "commands": plan.tree,
            "hit": Q(plan.hits, den),
            "checks": Q(plan.calls, den),
            "net": Q(plan.utility(fee), den * fee.denominator),
        }

    return {
        "observations": [(e // 2, 1 if e % 2 else -1) for e in row["history"]],
        "first_sets": row["first_sets"],
        "gross_first_gain": row["gross"],
        "first_margin": row["first_margin"],
        "greedy_loss": row["loss"],
        "unavoidable_loss": row["unavoidable"],
        "forced_gain": row["forced_gain"],
        "plans": {k: show(v) for k, v in row["plans"].items()},
    }


def summary(rows):
    return {
        "count": len(rows),
        "counts": {
            name: sum(r["flags"][name] for r in rows) for name in rows[0]["flags"]
        },
        "max_greedy_loss": max(r["loss"] for r in rows),
        "max_unavoidable_loss": max(r["unavoidable"] for r in rows),
        "max_forced_gain": max(r["forced_gain"] for r in rows),
    }


def group(histories, fee):
    rows = [evaluate(h, fee) for h in histories]
    examples = {}
    for flag, measure in (
        ("greedy_loss", "loss"),
        ("strict_even_best_tie", "unavoidable"),
        ("zero_gross_but_start", "loss"),
        ("nonpositive_net_but_start", "loss"),
        ("profitable_changed_first", "loss"),
        ("profitable_disjoint", "unavoidable"),
        ("forced_gain", "forced_gain"),
    ):
        winner = max(
            (r for r in rows if r["flags"][flag]),
            key=lambda r: r[measure],
            default=None,
        )
        examples[flag] = example(winner, fee) if winner is not None else None
    return {
        "fee": fee,
        "all": summary(rows),
        "by_length": [
            summary([r for r in rows if len(r["history"]) == n]) for n in range(4)
        ],
        "examples": examples,
    }


def audit():
    histories = [
        h for n in range(4) for h in combinations_with_replacement(range(16), n)
    ]
    if len(set(histories)) != 969:
        raise ArithmeticError("history count")
    results = [group(histories, fee) for fee in FEES]
    if (
        len(
            {
                (r["all"]["max_forced_gain"], r["all"]["counts"]["forced_gain"])
                for r in results
            }
        )
        != 1
    ):
        raise ArithmeticError("common fees changed equal-budget comparison")
    return {
        "by_fee": results,
        "inputs": INPUTS,
        "note": "Two consecutive cells per input in sensor order. Commands are [first, after negative, after positive]. -1 stops. Counts are over unique multisets, not probabilities. One may stop immediately. Greedy revisits that decision once. Both forced policies always pay twice.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(), sort_keys=True, allow_nan=False, default=str, separators=(",", ":")
        )
    )
