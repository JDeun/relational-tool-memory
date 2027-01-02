"""MICA. Compile a learned decision rule, then score its paths on a separate law."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_alhena as a
import rtm_repair_memodaydory_topaz as t
import rtm_repair_memodaydory_zenith as z

GROUPS = {
    "mix": (0, 1, 2, 3),
    "I": (0, 1),
    "C": (2, 3),
    "fresh": (0, 2),
    "original": (1, 3),
}
SLOTS = {7: (1, 2), 8: (3, 4)}
USES = {"now": 256, "next": 1024}
ASK = -1


def evidence(e, zero, one):
    """Ordered, nonmissing sign likelihoods with denominator e.denominator**seen."""
    bad = e.numerator
    good = e.denominator - bad
    first = good**zero * bad**one
    second = good**one * bad**zero
    if not zero + one:
        return 1, 1, 1, 1
    if zero and one:
        return first, second, 0, 0
    power = e.denominator ** (zero + one - 1)
    x, y = (good, bad) if zero else (bad, good)
    return first, second, x * power, y * power


def compile_rule(book, learned, n, e, m, c, budget, independent):
    """Bottom-up Bellman recursion. Missing responses consume only budget.

    For each ordered sign prefix, weight rewards by its unnormalized likelihood.
    At r remaining requests multiply by (D*K)**r, with D and K the denominators
    of error and missingness. A blank contributes K*m*D on the next scale, a
    signed response contributes K*(1-m) and advances the likelihood by D.
    """
    D, K = e.denominator, m.denominator
    blank = D * m.numerator
    visible = K - m.numerator
    unit = n * c.denominator
    terminals = {}
    choices = {}
    values = {}
    for left in range(budget + 1):
        scale = (D * K) ** left
        for seen in range(budget - left + 1):
            for zero in range(seen + 1):
                one = seen - zero
                key = zero, one
                if left == 0:
                    i0, i1, c0, c1 = evidence(e, zero, one)
                    x, y = (i0, i1) if independent else (i0 + c0, i1 + c1)
                    leaves = []
                    for (u, d), (v, f) in zip(*learned, strict=True):
                        up, down = x * u + y * v, x * d + y * f
                        q = Q(up, up + down) if up + down else Q(1, 2)
                        row = book.raw(q)
                        value = unit * (up * row[3] + down * row[7])
                        leaves.append((row, 2 * q >= 1, value, (up + down) * book.mass))
                    terminals[key] = leaves
                leaves = terminals[key]
                masks = [0] * len(leaves)
                best = [scale * l[2] for l in leaves]
                # Solve after-probe states first. Equal rewards keep stop, 7, 8, ask.
                for idx in reversed(range(len(leaves))):
                    cost = leaves[idx][3] * scale
                    if idx % 5 == 0:
                        for action, (s, r) in SLOTS.items():
                            offer = best[idx + s] + best[idx + r] - c.denominator * cost
                            if offer > best[idx]:
                                best[idx] = offer
                                masks[idx] = action
                    if left:
                        offer = visible * (
                            values[left - 1, zero + 1, one][idx]
                            + values[left - 1, zero, one + 1][idx]
                        )
                        offer += (
                            blank * values[left - 1, zero, one][idx]
                            - cost * c.numerator
                        )
                        if offer > best[idx]:
                            best[idx] = offer
                            masks[idx] = ASK
                values[left, zero, one] = best
                choices[left, zero, one] = masks
    return terminals, choices


def price(book, truth, n, e, m, c, rule, budget, skip=False):
    """Replay the frozen actions on all actual paths without optimizing on truth."""
    terminals, choices = rule
    D, K = e.denominator, m.denominator
    base = D * K
    blank = D * m.numerator
    visible = K - m.numerator
    stats = [[0] * 8 for _ in range(4)]

    def visit(i, zero, one, pre, post, factor):
        left = budget - pre - post
        slot = i % 5
        action = 0 if skip else choices[left, zero, one][i]
        if action == ASK:
            before = pre + int(not slot)
            after = post + int(bool(slot))
            if blank:
                visit(i, zero, one, before, after, factor * blank)
            if visible:
                visit(i, zero + 1, one, before, after, factor * visible)
                visit(i, zero, one + 1, before, after, factor * visible)
        elif action:
            for j in SLOTS[action]:
                visit(i + j, zero, one, pre, post, factor)
        else:
            row, positive, _, _ = terminals[zero, one][i]
            scale = factor * base**left
            for world, like in enumerate(evidence(e, zero, one)):
                if not like:
                    continue
                u, d = truth[world % 2][i]
                coeff = like * scale
                size = coeff * (u + d)
                acc = stats[world]
                acc[0] += size
                acc[1] += coeff * (u * row[0] + d * row[4])
                acc[2] += coeff * (u * row[3] + d * row[7])
                acc[3] += size * pre
                acc[4] += size * post
                acc[5] += size * bool(slot)
                acc[6] += size * (slot in SLOTS[7])
                acc[7] += coeff * (u if positive else d)

    for i in range(0, len(truth[0]), 5):
        visit(i, 0, 0, 0, 0, 1)
    target = sum(map(sum, truth[0][::5])) * base**budget
    if any(row[0] != target for row in stats):
        raise ArithmeticError("inconsistent actual mass")
    out = {}
    for name, indices in GROUPS.items():
        mass, hit, gross, pre, post, probe, seven, cause = map(
            sum, zip(*(stats[i] for i in indices), strict=True)
        )
        fee = (probe + c * (pre + post)) / (128 * n * mass)
        out[name] = {
            "F": Q(hit, 128 * book.mass * mass),
            "net": Q(gross, 128 * book.mass * mass) - fee,
            "pre": Q(pre, mass),
            "post": Q(post, mass),
            "probe": Q(probe, mass),
            "seven": Q(seven, mass),
            "cause": Q(cause, mass),
        }
    return out


def evaluate(book, learned, truth, n, e, m, c, budget=3, independent=False, skip=False):
    e, m, c = map(Q, (e, m, c))
    if skip:
        budget = 0
    rule = compile_rule(book, learned, n, e, m, c, budget, independent)
    return price(book, truth, n, e, m, c, rule, budget, skip)


def panel(book, learned, truth, n, e, m, c):
    e, m, c = map(Q, (e, m, c))
    rule = compile_rule(book, learned, n, e, m, c, 3, False)
    out = {
        key: price(book, truth, n, e, m, c, rule, budget, key == "skip")
        for key, budget in (("skip", 0), ("blind", 0), ("one", 1), ("three", 3))
    }
    out["independent"] = evaluate(book, learned, truth, n, e, m, c, independent=True)
    return out


def study():
    book = z.compile_book()
    data = a.laws()
    out = []
    for (h, n), e, m, c in product(
        USES.items(), (Q(1, 16), Q(1, 4)), (Q(0), Q(1, 4)), (Q(1, 32), Q(1, 8))
    ):
        laws = [data[k][h] for k in ("fresh", "original")]
        ref = t.solve(book, laws, n, e, m, c)
        maximum = Q(0)
        plans = {}
        for key, ind in (("mixed", False), ("independent", True)):
            rule = compile_rule(book, laws, n, e, m, c, 3, ind)
            for budget in range(4):
                stats = price(book, laws, n, e, m, c, rule, budget)
                for group, metrics in ref[budget][key].items():
                    for col, val in metrics.items():
                        maximum = max(maximum, abs(stats[group][col] - val))
                if budget == 3:
                    plans[key] = stats
        if maximum > Q(1, 10**12):
            raise ArithmeticError("TOPAZ mismatch")
        out.append(
            {
                "h": h,
                "e": str(e),
                "m": str(m),
                "c": str(c),
                "max_abs": maximum,
                "plans": plans,
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
