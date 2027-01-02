"""CANASTERO. Distinguish a shared reversal without training labels."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import pairwise, product
from math import comb, lcm

WORLDS = ("I", "II")
SIGNS = (1, -1)
SYMBOLS = ("agree", "contradict", "split")
N = (0, 1, 4, 16, 64)


def channel(s):
    return Q(7 if s > 0 else 1, 8)


def distribution(world, negative=Q(1, 2)):
    """Joint sign and reports. Only the scorer can see the sign."""
    assert world in WORLDS
    result = defaultdict(Q)
    for y, f, a, b, d in product(SIGNS, repeat=5):
        prior = negative if y < 0 else 1 - negative
        common = channel(f) if world == "II" else int(f > 0)
        # The standard D reads the original sign, before the common reversal.
        result[y, y * f * a, y * f * b, y * d] += (
            prior * common * channel(a) * channel(b) * channel(d)
        )
    assert sum(result.values()) == 1
    return result


def symbol(a, b, d):
    if a != b:
        return "split"
    return "agree" if d == a else "contradict"


def training(world):
    ab = defaultdict(Q)
    abd = defaultdict(Q)
    for (_, a, b, d), p in distribution(world).items():
        ab[a, b] += p
        abd[a, b, d] += p
    bins = dict.fromkeys(SYMBOLS, Q(0))
    copies = dict.fromkeys(SYMBOLS, 0)
    for key, p in abd.items():
        s = symbol(*key)
        bins[s] += p
        copies[s] += 1
    # Uniform signs imply that a grouped histogram loses no information.
    assert all(p * copies[symbol(*key)] == bins[symbol(*key)] for key, p in abd.items())
    return ab, abd, bins


def target(world):
    """Joint mass of each label with A=B=-. Never condition each world early."""
    mass = dict.fromkeys(SIGNS, Q(0))
    for (y, a, b, _), p in distribution(world, Q(1, 28)).items():
        if a == b == -1:
            mass[y] += p
    return mass


TARGET = tuple(map(target, WORLDS))


def decision(left, right):
    # World ID uses only training observations. The answer also uses A=B=-.
    guess = int(right > left)
    delta = sum(w * (m[-1] - m[1]) for w, m in zip((left, right), TARGET, strict=True))
    return guess, delta > 0


def evaluate(n, bins):
    denominator = lcm(*(p.denominator for row in bins for p in row.values()))
    units = [tuple(int(row[key] * denominator) for key in SYMBOLS) for row in bins]
    total = denominator**n
    ids = [0, 0]
    negatives = [0, 0]
    counts = [0, 0]
    for agree in range(n + 1):
        for contrary in range(n - agree + 1):
            split = n - agree - contrary
            ways = comb(n, agree) * comb(n - agree, contrary)
            likelihood = [p**agree * q**contrary * r**split for p, q, r in units]
            guess, choose_negative = decision(*likelihood)
            for i, weight in enumerate(likelihood):
                amount = ways * weight
                counts[i] += amount
                ids[i] += amount * (guess == i)
                negatives[i] += amount * choose_negative
    assert counts == [total, total]

    rows = {}
    for i, world in enumerate(WORLDS):
        mass = TARGET[i]
        p = sum(mass.values())
        rate = Q(negatives[i], total)
        rows[world] = {
            "identified": Q(ids[i], total),
            "negative": rate,
            "accuracy": (rate * mass[-1] + (1 - rate) * mass[1]) / p,
        }
    # The deployment event is more common in one world. Identification is
    # unconditional, but its answer and accuracy must reflect this selection.
    denom = sum(sum(m.values()) for m in TARGET)
    mixed = {
        key: sum(
            sum(mass.values()) * rows[world][key]
            for world, mass in zip(WORLDS, TARGET, strict=True)
        )
        / denom
        for key in ("negative", "accuracy")
    }
    mixed["identified"] = Q(sum(ids), 2 * total)
    rows["mixed"] = mixed
    return rows


def study():
    (ab, left, i), (also, right, ii) = map(training, WORLDS)
    assert ab == also
    assert all(left[key] == right[key] for key in left if key[0] != key[1])
    assert i["contradict"] != ii["contradict"]
    rows = {str(n): evaluate(n, (i, ii)) for n in N}
    for a, b in pairwise(N):
        for key in ("identified", "accuracy"):
            assert rows[str(a)]["mixed"][key] <= rows[str(b)]["mixed"][key]
    return {
        "same_ab": ab == also,
        "split_uninformative": i["split"] == ii["split"],
        "ab": {str(key): val for key, val in ab.items()},
        "evidence": {"I": i, "II": ii},
        "double_negative": {
            w: {"mass": sum(m.values()), "p_negative": m[-1] / sum(m.values())}
            for w, m in zip(WORLDS, TARGET, strict=True)
        },
        "summary": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
