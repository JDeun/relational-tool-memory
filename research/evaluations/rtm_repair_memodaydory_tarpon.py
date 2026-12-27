"""TARPON. Distinguish causal and execution uncertainty from noisy outcome reads."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from math import factorial, prod

SIGNS = (-1, 1)
# U never changes. A successful command sets X=-1, otherwise X remains +1.
CONFIGS = (("X", Q(1, 2)), ("X", Q(1)), ("U", Q(1)))
ACCURACIES = (Q(1, 2), Q(3, 4), Q(1))
STATES = tuple(product(range(3), ACCURACIES))
PROTOCOLS = {"a": (1, False), "b": (2, False), "c": (1, True), "d": (2, True)}
REPEATS = (1, 2, 4)
METER = Q(7, 8)
# Denominators divide 2 * 4**2 * 8 for a single execution.
SCALE = 256


def probability(observed, truth, accuracy):
    return accuracy if observed == truth else 1 - accuracy


def law(state, reads, meter):
    """Marginalize execution once per command, not once per sensor read.

    +1 in the final meter position says the command executed. No meter
    position exists in protocols a and b. The two noises are independent
    conditional on the actual result, which is shared by both reads.
    """
    index, accuracy = state
    cause, success = CONFIGS[index]
    if reads not in (1, 2) or accuracy not in ACCURACIES:
        raise ValueError("invalid read design")
    masses = []
    for obs in product(SIGNS, repeat=reads + int(meter)):
        mass = Q()
        for executed, prior in ((1, success), (-1, 1 - success)):
            result = -1 if executed == 1 and cause == "X" else 1
            weight = prior * prod(probability(y, result, accuracy) for y in obs[:reads])
            if meter:
                weight *= probability(obs[-1], executed, METER)
            mass += weight
        masses.append(mass)
    if min(masses) < 0 or sum(masses) != 1:
        raise ArithmeticError("invalid likelihood")
    return tuple(masses)


def partition(laws, indices):
    classes = {}
    for i in indices:
        classes.setdefault(laws[i], []).append(i)
    return list(classes.values())


def optimal(weights, labels):
    """Correct mass for coarse and full classification at one observable word."""
    coarse = Counter()
    for label, w in zip(labels, weights, strict=True):
        coarse[label] += w
    return max(coarse.values()), max(weights)


def integer_rows(laws):
    rows = []
    for law_row in laws:
        row = tuple(int(v * SCALE) for v in law_row)
        if sum(row) != SCALE:
            raise ArithmeticError("probability scale lost precision")
        rows.append(row)
    return rows


def accuracy(laws, labels, n):
    """IID commands given the same fixed setting, including its unknown sensor."""
    rows = integer_rows(laws)
    alphabet = range(len(rows[0]))
    totals = [0, 0]
    evidence = 0
    # Sufficient count vectors with their exact ordered-word multiplicity.
    for obs in combinations_with_replacement(alphabet, n):
        mult = factorial(n) // prod(factorial(v) for v in Counter(obs).values())
        weights = [prod(row[k] for k in obs) for row in rows]
        evidence += mult * sum(weights)
        for j, v in enumerate(optimal(weights, labels)):
            totals[j] += mult * v
    prior_den = len(rows) * SCALE**n
    if evidence != prior_den:
        raise ArithmeticError("missing observation words")
    return tuple(Q(v, prior_den) for v in totals)


def ordered_check(laws, labels, n):
    """Independent direct enumeration, with aggregation by label before max."""
    rows = integer_rows(laws)
    columns = tuple(zip(*rows, strict=True))
    groups = [
        [j for j, k in enumerate(labels) if k == label] for label in sorted(set(labels))
    ]
    coarse = fine = 0
    for letters in product(columns, repeat=n):
        masses = [prod(terms) for terms in zip(*letters, strict=True)]
        coarse += max(sum(masses[i] for i in group) for group in groups)
        fine += max(masses)
    scale = SCALE**n * len(rows)
    return Q(coarse, scale), Q(fine, scale)


def ceiling(classes, labels):
    # An ideal observer of the exact law cannot split an equality class.
    coarse = sum(max(Counter(labels[i] for i in group).values()) for group in classes)
    n = sum(map(len, classes))
    return Q(coarse, n), Q(len(classes), n)


def report_pair(values):
    return {"configuration": str(values[0]), "full_state": str(values[1])}


def study(reads, meter):
    labels = [h for h, _ in STATES]
    laws = [law(state, reads, meter) for state in STATES]
    classes = partition(laws, range(len(STATES)))
    uninformative = [i for i, (_, r) in enumerate(STATES) if r == Q(1, 2)]
    blind_classes = partition(laws, uninformative)
    bound = ceiling(classes, labels)
    results = {}
    previous = (Q(), Q())
    for n in REPEATS:
        rates = accuracy(laws, labels, n)
        if rates != ordered_check(laws, labels, n):
            raise ArithmeticError("ordered and compressed calculations disagree")
        if any(
            v < old or v > top
            for v, old, top in zip(rates, previous, bound, strict=True)
        ):
            raise ArithmeticError("impossible repeated-command accuracy")
        previous = rates
        results[str(n)] = report_pair(rates)
    return {
        "outcome_reads": reads,
        "execution_meter": meter,
        "equivalence_classes": classes,
        "all_distinct": len(classes) == len(STATES),
        "configuration_identifiable": bound[0] == 1,
        "law_known_ceiling": report_pair(bound),
        "iid_commands": results,
        "uninformative_sensor_classes": blind_classes,
        "uninformative_sensor_configuration_ceiling": str(
            ceiling(blind_classes, labels)[0]
        ),
    }


def audit():
    data = {name: study(*spec) for name, spec in PROTOCOLS.items()}
    # Marginalizing away one report cannot increase optimal accuracy.
    for less, more in (("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")):
        for n in map(str, REPEATS):
            before = data[less]["iid_commands"][n]
            after = data[more]["iid_commands"][n]
            if any(Q(after[k]) < Q(v) for k, v in before.items()):
                raise ArithmeticError("a richer protocol lost information")
    return {
        "states": [
            {
                "id": i,
                "configuration": h,
                "cause": CONFIGS[h][0],
                "execution_probability": str(CONFIGS[h][1]),
                "sensor_accuracy": str(r),
            }
            for i, (h, r) in enumerate(STATES)
        ],
        "meter_accuracy": str(METER),
        "protocols": data,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
