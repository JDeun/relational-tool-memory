"""THYME. Sum conditional likelihoods over observable histories and answers."""

import json
from fractions import Fraction as F
from itertools import product

SIGNS = (-1, 1)
TRUTHS = tuple(product(SIGNS, repeat=2))
CAUSES = ("common", "forward")
PRIORS = (F(1, 5), F(1, 2), F(4, 5))
METHODS = ("stop", "passive", "active", "wrong", "perfect", "blind", "independent")
CALLS = ("D+", "D-", "V+", "V-", "K+", "K-")
FEE = F(1, 64)
SHARE_IF_LINKED = F(3, 4)

Truth = tuple[int, int]
Mass = dict[Truth, F]


def channel(observed: int, target: int, hits: int) -> F:
    return F(hits if observed == target else 16 - hits, 16)


def report(m: int, q: F) -> tuple[F, F]:
    """Return P(M=m) and P(shared | M=m)."""
    linked = q * channel(m, 1, 13)
    probability = linked + (1 - q) * channel(m, -1, 13)
    return probability, SHARE_IF_LINKED * linked / probability


def history(a: int, b: int, c: int, u: int) -> Mass:
    """Joint masses before M, which is independent of (X,Y,A,B,C,U)."""
    return {
        (x, y): F(1, 4)
        * channel(a, x, 11)
        * channel(b, y, 13)
        * channel(c, x * y, 12)
        * channel(u, x, 12)
        for x, y in TRUTHS
    }


def positive(action: str, x: int, y: int, u: int, cause: str, shared: F) -> F:
    """Conditional probability of a positive reply, integrating out tool noise."""
    if action[0] == "V":
        return channel(1, y, 13)
    if action[0] == "K":
        return channel(1, x * y, 12)
    shared_signal = -u if cause == "forward" and action == "D-" else u
    # On the unshared path two independent signs agree with probability 226/256.
    fresh = F(226 if x == 1 else 30, 256)
    return shared * channel(1, shared_signal, 15) + (1 - shared) * fresh


def replies(mass: Mass, action: str, u: int, cause: str, shared: F) -> tuple[Mass, ...]:
    if action == "stop":
        return (mass,)
    plus = {
        (x, y): weight * positive(action, x, y, u, cause, shared)
        for (x, y), weight in mass.items()
    }
    minus = {xy: weight - plus[xy] for xy, weight in mass.items()}
    return minus, plus


def answer(mass: Mass) -> Truth:
    return max(TRUTHS, key=mass.__getitem__)


def plan(
    mass: Mass, u: int, cause: str, shared: F, method: str
) -> tuple[str, tuple[Truth, ...]]:
    """Compare unnormalized expected joint rewards in the assumed model."""
    initial = answer(mass)
    best = "stop", (initial,)
    value = mass[initial]
    if method == "stop":
        return best
    cost = FEE * sum(mass.values())
    for action in CALLS:
        if method == "passive" and action.endswith("-"):
            continue
        branches = replies(mass, action, u, cause, shared)
        guesses = tuple(answer(branch) for branch in branches)
        reward = sum(row[xy] for row, xy in zip(branches, guesses, strict=True)) - cost
        if reward > value:
            value = reward
            best = action, guesses
    return best


def assumptions(method: str, cause: str, shared: F, m: int, q: F) -> tuple[str, F]:
    if method == "wrong":
        return ("forward" if cause == "common" else "common"), shared
    if method == "perfect":
        return cause, SHARE_IF_LINKED if m == 1 else F(0)
    if method == "blind":
        return cause, SHARE_IF_LINKED * q
    if method == "independent":
        return cause, F(0)
    return cause, shared


def scores(cause: str, q: F) -> dict[str, dict[str, F]]:
    keys = ("joint", "flip", "D", "V", "K", "fixed", "lost")
    totals = {method: dict.fromkeys(keys, F(0)) for method in METHODS}
    for a, b, c, u, m in product(SIGNS, repeat=5):
        mass = history(a, b, c, u)
        stopped = answer(mass)
        probability, shared = report(m, q)
        weight = probability * sum(mass.values())
        for method, counts in totals.items():
            assumed_cause, assumed_share = assumptions(method, cause, shared, m, q)
            action, guesses = plan(mass, u, assumed_cause, assumed_share, method)
            if action != "stop":
                counts[action[0]] += weight
                if action.endswith("-"):
                    counts["flip"] += weight
            # Use the actual law only after committing to the action and decoder.
            actual = replies(mass, action, u, cause, shared)
            for branch, guess in zip(actual, guesses, strict=True):
                correct = probability * branch[guess]
                counts["joint"] += correct
                if guess != stopped:
                    counts["fixed"] += correct
                    counts["lost"] += probability * branch[stopped]

    for counts in totals.values():
        counts["calls"] = counts["D"] + counts["V"] + counts["K"]
        counts["net"] = counts["joint"] - FEE * counts["calls"]
        # Any two distinct consistent (X,Y,XY) triples agree in exactly one sign.
        counts["hit"] = (1 + 2 * counts["joint"]) / 3
    return totals


def main() -> None:
    results = {cause: {str(q): scores(cause, q) for q in PRIORS} for cause in CAUSES}
    print(json.dumps({"scores": results}, default=str, sort_keys=True))


if __name__ == "__main__":
    main()
