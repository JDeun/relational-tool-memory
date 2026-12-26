"""CARAWAY. Integrate frozen decisions under the actual MINT device law."""

import json
import sys
from fractions import Fraction
from itertools import product
from math import prod

from rtm_repair_memodaydory_mint import SIGNS, Wiring, wiring

HISTORIES = tuple(product(SIGNS, repeat=5))
TRUTHS = tuple((x, y, x * y) for x, y in product(SIGNS, repeat=2))
MODES = ("adaptive", "force", "stop")
RATES = ("joint", "calls", "flip", "no_gain", "fixed", "lost")

type Joint = list[list[Fraction]]


def likelihood(observed: int, source: int, accuracy: int) -> Fraction:
    return Fraction(accuracy if observed == source else 32 - accuracy, 32)


def positive(
    hw: Wiring, truth: tuple[int, ...], link: int, u: int, action: int
) -> Fraction:
    """P(displayed reply = +1 | X,Y,L,displayed U,action)."""
    port, flip = divmod(action - 1, 2)
    channel = hw.z_order[port]
    raw_positive = hw.polarity[4 + port]
    if channel:
        remaining = [t for i, t in enumerate(truth) if i != hw.target]
        return likelihood(raw_positive, remaining[channel - 1], (25, 24)[channel - 1])

    # A shared D starts with the actual pre-display U, including its realized error.
    shared = u * hw.polarity[3]
    if hw.forward and flip:
        shared = -shared
    share = Fraction(hw.share, 16) if link == 1 else Fraction(0)
    fresh = sum(
        likelihood(first, truth[hw.target], 30) * likelihood(raw_positive, first, 29)
        for first in SIGNS
    )
    return share * likelihood(raw_positive, shared, 29) + (1 - share) * fresh


def joint(hw: Wiring, q: Fraction, history: tuple[int, ...]) -> Joint:
    """Mass by stop or action/reply, then XY. Each action marginalizes to stop."""
    table = [[Fraction(0)] * 4 for _ in range(13)]
    u, marker = history[3:]
    for i, truth in enumerate(TRUTHS):
        front = prod(
            likelihood(history[j] * hw.polarity[j], truth[k], (22, 25, 23)[k])
            for j, k in enumerate(hw.a_order)
        )
        prior = front * likelihood(u * hw.polarity[3], truth[hw.target], 23) / 4
        for link, probability in ((-1, 1 - q), (1, q)):
            mass = prior * probability * likelihood(marker, link, hw.marker)
            table[0][i] += mass
            for action in range(1, 7):
                plus = mass * positive(hw, truth, link, u, action)
                table[2 * action - 1][i] += mass - plus
                table[2 * action][i] += plus
    return table


def score(policy: list[list[int]], law: list[Joint], mode: str) -> dict:
    rates = dict.fromkeys(RATES, Fraction(0))
    no_gain_histories = 0
    for row, table in zip(policy, law, strict=True):
        adaptive, force, *answers = row
        action = {"adaptive": adaptive, "force": force, "stop": 0}[mode]
        stop = answers[0]
        baseline = table[0][stop]
        if not action:
            rates["joint"] += baseline
            continue

        mass = sum(table[0])
        rates["calls"] += mass
        if action % 2 == 0:
            rates["flip"] += mass
        right = Fraction(0)
        for index in (2 * action - 1, 2 * action):
            answer = answers[index]
            branch = table[index]
            right += branch[answer]
            if answer != stop:
                rates["fixed"] += branch[answer]
                rates["lost"] += branch[stop]
        rates["joint"] += right
        # Both sides have the same history mass. Compare before subtracting cost.
        if right <= baseline:
            rates["no_gain"] += mass
            no_gain_histories += 1
    return summarize(rates, no_gain_histories)


def summarize(rates: dict[str, Fraction], no_gain_histories: int) -> dict:
    # Distinct consistent triples agree on exactly one of the three signs.
    return {
        **rates,
        "hit": (1 + 2 * rates["joint"]) / 3,
        "net": rates["joint"] - rates["calls"] / 64,
        "no_gain_histories": no_gain_histories,
        "no_gain_given_call": rates["no_gain"] / rates["calls"]
        if rates["calls"]
        else None,
    }


def average(parts: list[dict]) -> dict:
    rates = {key: sum(part[key] for part in parts) / len(parts) for key in RATES}
    return summarize(rates, sum(part["no_gain_histories"] for part in parts))


def evaluate(records: list[dict]) -> dict:
    keys = [(r["device"], Fraction(r["q"])) for r in records]
    devices = {d for d, _ in keys}
    priors = {q for _, q in keys}
    if (
        not keys
        or len(keys) != len(set(keys))
        or set(keys) != set(product(devices, priors))
    ):
        raise ValueError("Expected one record per device and prior combination")
    names = sorted(records[0]["policies"])
    conditions = []
    for (device, q), record in sorted(zip(keys, records, strict=True)):
        policies = record["policies"]
        if not names or sorted(policies) != names:
            raise ValueError("Inconsistent policy names")
        hw = wiring(device)
        law = [joint(hw, q, h) for h in HISTORIES]
        if sum(sum(t[0]) for t in law) != 1:
            raise ArithmeticError("History mass does not sum to one")
        results = {}
        for name in names:
            rows = policies[name]
            if any(
                len(row) != 15
                or row[0] not in range(7)
                or row[1] not in range(1, 7)
                or any(a not in range(4) for a in row[2:])
                for row in rows
            ):
                raise ValueError(f"Invalid frozen decision for {name}")
            results[name] = {mode: score(rows, law, mode) for mode in MODES}
        conditions.append({"device": device, "q": str(q), "policies": results})

    aggregate = {
        name: {
            mode: average([c["policies"][name][mode] for c in conditions])
            for mode in MODES
        }
        for name in names
    }
    return {"aggregate": aggregate, "conditions": conditions}


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as source:
        print(json.dumps(evaluate(json.load(source)), default=str, sort_keys=True))
