"""PIPEFISH. Exact joint decisions for two questions without answer feedback.

Each paid old pair uses a fresh event. Its world persists across events. Given
a past consisting only of single-channel events, any next chosen channel has
a uniform sign in every world. Conditional on either action, either outcome
thus has probability 1/2 in every world, even with adaptive channel selection.
This does not apply to two different channels measured on the same event.
"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import comb, prod

SIGNS = (1, -1)
BITS = tuple(product(SIGNS, repeat=3))
ANSWERS = tuple(product(SIGNS, repeat=2))
LENGTHS = (0, 1, 4, 16, 64)
DIRECTIONS = {"same": (1, 1, 1), "unrelated": (0, 0, 0), "reverse": (1, -1, -1)}
PRICE = Q(1, 128)
FUTURE = 128


def latent(world):
    """Independent channel draws conditional on H, checked by pair moments."""
    d = DIRECTIONS[world]
    out = {}
    for bits in BITS:
        mass = sum(
            Q(1, 2) * prod(Q(2 + h * z * t, 4) for z, t in zip(bits, d)) for h in SIGNS
        )
        b, c, e = (z * t for z, t in zip(bits, d))
        if mass != Q(4 + b * c + c * e + e * b, 32):
            raise ArithmeticError("hidden expansion")
        out[bits] = mass
    if sum(out.values()) != 1:
        raise ArithmeticError("hidden mass")
    return out


def old_pair(world):
    """Enumerate random actions and success signs for channels one and two."""
    law = defaultdict(Q)
    for bits, p in latent(world).items():
        for u, v, i, j in product(SIGNS, repeat=4):
            success = (u * bits[0] * i, v * bits[1] * j)
            law[u * success[0], v * success[1]] += p * Q(
                (7 if i == 1 else 1) * (7 if j == 1 else 1), 4 * 64
            )
    d = DIRECTIONS[world]
    for (x, y), p in law.items():
        if p != Q(64 + 9 * d[0] * d[1] * x * y, 256):
            raise ArithmeticError("paired observations")
    return law


def counts(world, n):
    """Distribute the number of agreements by paths and by a binomial law."""
    law = old_pair(world)
    p = law[1, 1] + law[-1, -1]
    mass = [Q(1)]
    for _ in range(n):
        step = [Q()] * (len(mass) + 1)
        for k, prev in enumerate(mass):
            for (i, j), weight in law.items():
                step[k + (i == j)] += prev * weight
        mass = step
    exact = [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]
    if exact != mass or sum(mass) != 1:
        raise ArithmeticError("history counts")
    return mass


def fresh(world, observed):
    """Conditional law given the first noisy report. No second probe."""
    prior = latent(world)
    for i in range(3):
        for action in SIGNS:
            for success in SIGNS:
                p = sum(
                    mass * Q(7 if action * success == bits[i] else 1, 8)
                    for bits, mass in prior.items()
                )
                if p != Q(1, 2):
                    raise ArithmeticError("single observation identifies a world")
    return {b: p * Q(7 if b[0] == observed else 1, 4) for b, p in prior.items()}


def mixture(left, right, weight):
    return {b: weight * left[b] + (1 - weight) * right[b] for b in BITS}


def separate(law):
    """Keep all three predictive marginals, discarding their dependence."""
    plus = [sum(p for b, p in law.items() if b[i] > 0) for i in range(3)]
    return {b: prod(p if x > 0 else 1 - p for x, p in zip(b, plus)) for b in BITS}


def targets(law, index):
    """The second target is a deterministic majority, with no correctness cue."""
    out = dict.fromkeys(ANSWERS, Q())
    for b, p in law.items():
        out[b[index], 1 if sum(b) > 0 else -1] += p
    if sum(out.values()) != 1:
        raise ArithmeticError("question mass")
    return out


def check_joint(world, observed, index, law):
    """Independent analytic check via majority = (B1+B2+B3-B1 B2 B3)/2."""
    i, j, k = DIRECTIONS[world]
    ab, ac, bc = Q(i * j, 4), Q(i * k, 4), Q(j * k, 4)
    if index == 2:
        ab, ac = ac, ab
    x = Q(3, 4) * observed
    first = ab * x
    second = x * (1 + ab + ac - bc) / 2
    cross = (1 + ab + bc - ac) / 2
    for (a, b), p in law.items():
        if p != (1 + a * first + b * second + a * b * cross) / 4:
            raise ArithmeticError("majority moments")


def choices(law, individual=False):
    if individual:
        scores = {
            a: sum(p * ((a[0] == b[0]) + (a[1] == b[1])) for b, p in law.items())
            for a in ANSWERS
        }
    else:
        scores = law
    best = max(scores.values())
    return tuple(a for a in ANSWERS if scores[a] == best)


def reward(actual, opts, baseline):
    pick = opts[0]
    return {
        "joint": actual[pick],
        "first": sum(p for b, p in actual.items() if b[0] == pick[0]),
        "majority": sum(p for b, p in actual.items() if b[1] == pick[1]),
        "tied": int(len(opts) > 1),
        "joint_uniform_ties": sum(actual[o] for o in opts) / len(opts),
        "same_as_n0": int(pick == baseline[0]),
        "same_optimal_set_as_n0": int(opts == baseline),
    }


def evaluate(other, n):
    worlds = ("same", other)
    histories = {w: counts(w, n) for w in worlds}
    rows = {w: defaultdict(lambda: defaultdict(Q)) for w in worlds}
    for x, index in product(SIGNS, (1, 2)):
        hidden = {w: fresh(w, x) for w in worlds}
        actual = {w: targets(hidden[w], index) for w in worlds}
        for w in worlds:
            check_joint(w, x, index, actual[w])

        def predict(prob, hidden=hidden, index=index):
            law = mixture(hidden["same"], hidden[other], prob)
            joint = targets(law, index)
            return {
                "mixture": choices(joint),
                "product": choices(targets(separate(law), index)),
                "individual": choices(joint, True),
            }

        initial = predict(Q(1, 2))
        for k in range(n + 1):
            plus = histories["same"][k]
            other_mass = histories[other][k]
            decisions = predict(plus / (plus + other_mass))
            for w in worlds:
                # A world is consulted only for scoring and the oracle control.
                best = choices(actual[w])
                for method, opts in {**decisions, "oracle": best}.items():
                    base = best if method == "oracle" else initial[method]
                    for key, value in reward(actual[w], opts, base).items():
                        rows[w][method][key] += histories[w][k] * value / 4
    average = {
        method: {
            key: (value + rows[other][method][key]) / 2 for key, value in scores.items()
        }
        for method, scores in rows["same"].items()
    }
    rows["equal_prior"] = average
    ceiling = average["oracle"]["joint"]
    optimum = average["mixture"]["joint"]
    if optimum > ceiling or any(
        average[m]["joint"] > optimum for m in ("product", "individual")
    ):
        raise ArithmeticError("Bayes joint ceiling")
    return rows


def scenario(other):
    results = {str(n): evaluate(other, n) for n in LENGTHS}
    for key, rows in results.items():
        setup = 2 * int(key) * PRICE
        for w, methods in rows.items():
            for method, row in methods.items():
                base = results["0"][w][method]["joint"]
                gain = FUTURE * (row["joint"] - base)
                row.update(
                    expected_joint_hits=FUTURE * row["joint"],
                    gross_gain_over_own_n0=gain,
                    setup_cost=setup,
                    fresh_cost=FUTURE * PRICE,
                    net=FUTURE * (row["joint"] - PRICE) - setup,
                    net_gain_over_own_n0=gain - setup,
                )
    return results


def study():
    return {
        "scenarios": {w: scenario(w) for w in ("unrelated", "reverse")},
        "directions": DIRECTIONS,
        "pilot_agreement": {w: 2 * old_pair(w)[1, 1] for w in DIRECTIONS},
        "one_channel_success_given_action": Q(1, 2),
        "tie_order": ANSWERS,
        "followups_without_learning": FUTURE,
        "price": PRICE,
        "accounting": "Each row includes 2n pilot checks and one fresh check per event, including matched-budget oracle. Gains compare with the same method at n=0.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )
