"""SCULPIN. Reuse noisy XOR checks across tools without answer feedback.

One regime is drawn before the stream. Its hidden role bits are independently
redrawn per tool. A skip leaves the regime prior unchanged and advances the
clock. It never prevents a check on a later tool.
"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_pikeperch as p

STAY = Q(7, 8)
FEE = Q(1, 8)
ARMS = ("optimal", "myopic", "never", "always", "forget", "always_forget")
BITS = (0, 1)


def report_one(lam):
    # Shared bits never disagree. Two independent Bernoulli(1/4) bits
    # disagree with probability 3/8, followed by a symmetric error of 1/8.
    return Q(1, 8) + Q(3, 4) * (1 - lam) * Q(3, 8)


@cache
def belief(old, n, k):
    """Posterior given only the n purchased receipts, of which k were ones."""
    if not 0 <= k <= n:
        raise ValueError("invalid count")

    def likelihood(lam):
        r = report_one(lam)
        return r**k * (1 - r) ** (n - k)

    keep = STAY * likelihood(old)
    move = (1 - STAY) * likelihood(1 - old)
    prob = keep / (keep + move)
    return prob, prob * old + (1 - prob) * (1 - old)


class Plan(NamedTuple):
    check: bool
    answers: tuple
    immediate: Q


@cache
def plan(lam, check):
    w = p.prior(lam)
    if not check:
        hits, answer = p.terminal(w, 4)
        return Plan(False, (answer,), Q(hits, sum(w)))
    results = [p.terminal(p.observe(w, 3, z), 4) for z in BITS]
    return Plan(
        True,
        tuple(answer for _, answer in results),
        Q(sum(h for h, _ in results), 8 * sum(w)) - FEE,
    )


class Choice(NamedTuple):
    skip: Q
    buy: Q

    @property
    def check(self):
        return self.buy > self.skip

    @property
    def value(self):
        return max(self.skip, self.buy)


@cache
def solve(old, n, k, left):
    if left < 1:
        raise ValueError("empty horizon")
    _, lam = belief(old, n, k)
    skip = plan(lam, False).immediate
    buy = plan(lam, True).immediate
    if left > 1:
        skip += solve(old, n, k, left - 1).value
        one = report_one(lam)
        buy += (1 - one) * solve(old, n + 1, k, left - 1).value + one * solve(
            old, n + 1, k + 1, left - 1
        ).value
    return Choice(skip, buy)


def policy(old, n, k, left, arm):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if arm in ("forget", "always_forget"):
        n = k = 0
    _, lam = belief(old, n, k)
    if arm in ("always", "always_forget", "never"):
        check = arm != "never"
    else:
        check = solve(old, n, k, left if arm == "optimal" else 1).check
    return plan(lam, check)


@cache
def outcomes(actual, chosen):
    """Independent latent enumeration under a fixed regime and frozen answers.

    A missing report is represented by None, never by a fictitious zero.
    Only the report probability is used for updating future belief states.
    """
    branches = {}
    for z in BITS if chosen.check else (None,):
        mass = hits = all_four = Q()
        prediction = chosen.answers[z if chosen.check else 0]
        for s, a, b in product(BITS, repeat=3):
            number = s + a + b
            independent = Q(3 ** (3 - number), 64)
            common = {0: Q(3, 4), 3: Q(1, 4)}.get(number, Q())
            prior = actual * common + (1 - actual) * independent
            w = prior if z is None else prior * Q(7 if z == (s ^ a) else 1, 8)
            targets = tuple(1 - 2 * v for v in (a, b, s ^ a, 1 ^ s ^ b))
            correct = sum(x == y for x, y in zip(prediction, targets, strict=True))
            mass += w
            hits += w * correct
            all_four += w * (correct == 4)
        branches[z] = (mass, hits, all_four)
    if sum(v[0] for v in branches.values()) != 1:
        raise ArithmeticError("latent mass")
    if chosen.check and branches[1][0] != report_one(actual):
        raise ArithmeticError("receipt distribution")
    return branches


def evaluate(old, actual, horizon, arm):
    """Forward path masses. The true regime enters scoring only."""
    live = {(0, 0): Q(1)}
    hits = all_four = Q()
    purchases = []
    for left in range(horizon, 0, -1):
        step = defaultdict(Q)
        calls = Q()
        for (n, k), prob in live.items():
            chosen = policy(old, n, k, left, arm)
            calls += prob * chosen.check
            for z, (mass, hit, joint) in outcomes(actual, chosen).items():
                # The count is retained for path accounting. Forgetting arms
                # explicitly discard these counts at each policy invocation.
                key = (n, k) if z is None else (n + 1, k + z)
                step[key] += prob * mass
                hits += prob * hit
                all_four += prob * joint
        if sum(step.values()) != 1:
            raise ArithmeticError("forward mass")
        purchases.append(calls)
        live = step
    calls = sum(purchases, Q())
    if calls != sum(n * prob for (n, _), prob in live.items()):
        raise ArithmeticError("paid count")
    return {
        "hits": hits,
        "all_four": all_four,
        "calls": calls,
        "cost": calls * FEE,
        "net": hits - calls * FEE,
        "check_by_tool": purchases,
    }


def mixture(a, b):
    def combine(x, y):
        return STAY * x + (1 - STAY) * y

    return {
        k: [combine(u, v) for u, v in zip(x, b[k], strict=True)]
        if isinstance(x, list)
        else combine(x, b[k])
        for k, x in a.items()
    }


def comparison(old, horizon):
    rows = {}
    for arm in ARMS:
        stay = evaluate(old, old, horizon, arm)
        change = evaluate(old, 1 - old, horizon, arm)
        rows[arm] = {"stay": stay, "change": change, "mixture": mixture(stay, change)}
    optimal = solve(old, 0, 0, horizon)
    gaps = {name: optimal.value - row["mixture"]["net"] for name, row in rows.items()}
    if gaps["optimal"] or min(gaps.values()) < 0:
        raise ArithmeticError("Bellman versus latent paths")
    if rows["forget"]["mixture"]["net"] != horizon * solve(old, 0, 0, 1).value:
        raise ArithmeticError("forgetting control")
    return {
        "tools": horizon,
        "policies": rows,
        "mixture_loss": gaps,
        "first_action_values": optimal._asdict(),
        "first_check": optimal.check,
        "gain_over_myopic": gaps["myopic"],
        "gain_over_forget": gaps["forget"],
        "always_gain_over_always_forget": gaps["always_forget"] - gaps["always"],
    }


def study():
    return {
        "prior_stay": STAY,
        "fee": FEE,
        "by_old_lambda": {
            str(old): [comparison(old, t) for t in range(1, 7)] for old in p.RATES
        },
        "note": "One environment for the full stream. Hits sum the four answers per tool. all_four counts expected tools with all four correct. Scoring is separate from learning. Ties skip the present check. Forget uses current reports only. Gaps favor the mixture-optimal policy. Equal utilities do not establish identification of the regime.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, allow_nan=False, separators=(",", ":"), default=str
        )
    )
