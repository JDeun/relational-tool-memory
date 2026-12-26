"""DOLPHIN. History-conditioned plan codes for correcting one past S bit."""

import json
from collections import Counter, defaultdict
from itertools import product
from math import prod

import rtm_repair_memodaydory_bitt as bitt
import rtm_repair_memodaydory_towline as towline


def correct(history):
    s, c, now = history
    return ((1 - s[0], *s[1:]), c, now)


def posterior(modes, twice_rho, history):
    """Unnormalized weights in BITT order, marginalizing all past states."""
    s, c, now = history
    states = tuple(product((0, 1), repeat=1 + len(modes)))
    old = []
    for x, mass in zip(states, bitt.posterior(s)):
        emission = bitt.emission(modes, x, s, twice_rho)
        for m, bit in zip(modes, c):
            one = emission[f"C{m}"]
            mass *= one if bit else 8 - one
        old.append(mass)

    def predict(y):
        return sum(
            mass * prod(7 if a == b else 1 for a, b in zip(x, y))
            for x, mass in zip(states, old)
        )

    return tuple(predict(y) * w for y, w in zip(states, bitt.posterior(now)))


def decide(weights):
    """First-action indices are stop, requested C in mode order, then D."""
    mass = sum(weights[0])
    gross, replies = towline.returns(weights)
    _, choices = towline.choices(gross, mass)
    i = choices[0]
    unique = [bitt.strict_action(w) is not None for w in weights]
    chosen = unique[2 * i - 1 : 2 * i + 1] if i else unique[:1]
    return {
        "plan": (i, *replies[i]),
        "choices": choices,
        "netNumerators": (gross[0], *(v - mass for v in gross[1:])),
        "denominator": 32 * mass,
        "uniquePlan": len(choices) == 1 and all(chosen),
        "allBranchesStrict": len(choices) == 1 and all(unique),
    }


def decisions(modes, twice_rho, history, pi, grid):
    before, probes = bitt.matrices(modes, history[2], twice_rho, pi)
    rows = [before, *(r for pair in probes.values() for r in pair)]
    return {ab: decide([bitt.apply(r, q) for r in rows]) for ab, q in grid.items()}


def conflict(original, corrected, criterion=None):
    """Keep one input per old plan and set of optimal corrected first actions."""
    seen = defaultdict(dict)
    for ab, old in original.items():
        new = corrected[ab]
        if criterion and not (old[criterion] and new[criterion]):
            continue
        group = seen[old["plan"]]
        for choices, other in group.items():
            if set(choices).isdisjoint(new["choices"]):
                return [
                    {"ab": x, "original": original[x], "corrected": corrected[x]}
                    for x in (other, ab)
                ]
        group.setdefault(new["choices"], ab)
    return None


def verify_codes(original, corrected):
    """Build local codebooks in both directions. Only codes pass between edits."""
    pairs = [(old["plan"], corrected[x]["plan"]) for x, old in original.items()]
    book = sorted(set(pairs))
    reverse = sorted((right, left) for left, right in book)
    encode = {pair: i for i, pair in enumerate(book)}
    encode_reverse = {pair: i for i, pair in enumerate(reverse)}
    edit = [encode_reverse[right, left] for left, right in book]
    undo = [encode[right, left] for left, right in reverse]
    for pair in pairs:
        start = encode[pair]
        fixed = edit[start]
        restored = undo[fixed]
        replayed = edit[restored]
        if (
            (book[start][0], reverse[fixed][0]) != pair
            or restored != start
            or replayed != fixed
        ):
            raise ArithmeticError(
                "Plan code did not survive correction, undo and replay"
            )
    return len({left for left, _ in book}), len(book)


def evaluate(modes, twice_rho, grid):
    width = len(modes)
    histories = tuple(product(product((0, 1), repeat=width), repeat=3))
    posteriors = {h: posterior(modes, twice_rho, h) for h in histories}
    # Uniform state, past S and C, transition, current S.
    total = 2 ** (width + 1) * 32**width * 8 ** (width + 1) * 4**width
    if sum(map(sum, posteriors.values())) != total or not all(
        sum(pi) for pi in posteriors.values()
    ):
        raise ArithmeticError("Invalid history probabilities")

    plans = {
        h: decisions(modes, twice_rho, h, pi, grid) for h, pi in posteriors.items()
    }
    hist = {"original": Counter(), "pair": Counter()}
    worst = {}
    witnesses = {
        key: {"histories": 0, "example": None}
        for key in ("disjoint", "uniquePlan", "allBranchesStrict")
    }
    for h, original in plans.items():
        corrected = plans[correct(h)]
        counts = verify_codes(original, corrected)
        for label, count in zip(hist, counts):
            bits = (count - 1).bit_length()
            hist[label][bits] += 1
            if label not in worst or count > worst[label]["codes"]:
                worst[label] = {"codes": count, "bits": bits, "history": h}
        for key, record in witnesses.items():
            pair = conflict(original, corrected, None if key == "disjoint" else key)
            if pair:
                record["histories"] += 1
                if record["example"] is None:
                    record["example"] = {"history": h, "pair": pair}
    return {
        "request": "joint" if width == 2 else f"single{modes[0]}",
        "rho": ("0", "1/2", "1")[twice_rho],
        "actions": ["stop", *(f"C{m}" for m in modes), "D"],
        "histories": len(histories),
        "undoReplayChecks": len(histories) * len(grid),
        "bits": hist,
        "worst": worst,
        "conflicts": witnesses,
    }


def run():
    grid = {
        (a, b): ((16 - a) * (16 - b), (16 - a) * b, a * (16 - b), a * b)
        for a, b in product(range(1, 16), repeat=2)
    }
    return {
        "experiment": "DOLPHIN",
        "cost": "1/32",
        "inputs": len(grid),
        "abDenominator": 16,
        "historyOrder": ["pastS", "pastC", "currentS"],
        "planOrder": "Action index then answer indices in probe outcome order.",
        "uniquePlan": "Unique optimal action and replies on its branches at both histories.",
        "allBranchesStrict": "Unique optimal action and unique replies even for unchosen actions.",
        "results": [
            evaluate(modes, rho, grid)
            for modes in ((0,), (1,), (0, 1))
            for rho in range(3)
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
