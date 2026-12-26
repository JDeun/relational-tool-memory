"""PELICAN. Integer integration and affine readout cardinality bounds."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb, prod

REPORTS = ((3, 3, 4), (2, 5, 16))
CODES = tuple(product((0, 1), repeat=3))
NAMES = tuple("".join("+" if bit else "-" for bit in code) for code in CODES)
FULL = (1 << len(CODES)) - 1


def likelihoods(reports):
    """For each pair of positive counts return joint masses with - and + truth."""
    unit = 2 * prod(d**n for n, _, d in reports)
    table = {}
    for counts in product(*(range(n + 1) for n, _, _ in reports)):
        pair = []
        for truth in (0, 1):
            weight = 1
            for k, (n, p, d) in zip(counts, reports, strict=True):
                plus = p if truth else d - p
                weight *= comb(n, k) * plus**k * (d - plus) ** (n - k)
            pair.append(weight)
        table[counts] = tuple(pair)
    if any(2 * sum(col) != unit for col in zip(*table.values(), strict=True)):
        raise ArithmeticError("unnormalized truth channel")
    return unit, table


def payoffs(rows):
    """Unnormalized expected number of correct bits and all-three probability."""
    sums = [a + b for a, b in rows]
    other = [sums[1] * sums[2], sums[0] * sums[2], sums[0] * sums[1]]
    individual = []
    joint = []
    for code in CODES:
        correct = [row[i] for row, i in zip(rows, code, strict=True)]
        individual.append(sum(x * y for x, y in zip(correct, other, strict=True)))
        joint.append(prod(correct))
    return individual, joint


def integrate(table):
    """For each nonempty codebook, allow a new best code at each observation.
    Maximize the two objectives separately before integrating.
    """
    individual = [0] * (FULL + 1)
    joint = [0] * (FULL + 1)
    best_i = [0] * (FULL + 1)
    best_j = [0] * (FULL + 1)
    splits = [
        (mask, mask & (mask - 1), (mask & -mask).bit_length() - 1)
        for mask in range(1, FULL + 1)
    ]
    for rows in product(table.values(), repeat=3):
        one, all_three = payoffs(rows)
        for mask, rest, i in splits:
            best_i[mask] = max(best_i[rest], one[i])
            best_j[mask] = max(best_j[rest], all_three[i])
            individual[mask] += best_i[mask]
            joint[mask] += best_j[mask]
    return individual, joint


def signs(mask):
    return [name for i, name in enumerate(NAMES) if mask & (1 << i)]


def optimum(values, unit, masks):
    largest = max(values[i] for i in masks)
    return {
        "upper": Q(largest, unit),
        "loss_vs_full": Q(values[FULL] - largest, unit),
        "maximizers": [signs(i) for i in masks if values[i] == largest],
    }


def summary(individual, joint, unit, masks):
    return {
        "sets": len(masks),
        "individual": optimum(individual, 3 * unit, masks),
        "joint": optimum(joint, unit, masks),
    }


def cap(d):
    return sum(comb(3, j) for j in range(min(d, 3) + 1))


def affine(rows, point):
    return tuple(
        sum(a * x for a, x in zip(weights, point, strict=True)) + offset
        for weights, offset in rows
    )


def label(scores):
    return "".join("+" if x >= 0 else "-" for x in scores)


def witness(d):
    # Each array starts with a d-by-d identity block in its normals, or
    # (for d=1) a nonzero slope, so the effective dimensions are exact.
    if d == 1:
        rows = tuple(((1,), b) for b in (2, 0, -2))
        points = [(x,) for x in (-3, -1, 1, 3)]
    elif d == 2:
        rows = (((1, 0), 0), ((0, 1), 0), ((-1, -1), -4))
        points = [(-1, -1), (-3, -3), (-1, 1), (-6, 1), (1, -1), (1, -6), (1, 1)]
    elif d == 3:
        rows = tuple((tuple(int(i == j) for j in range(3)), 0) for i in range(3))
        points = list(product((-1, 1), repeat=3))
    else:
        raise ValueError("expected rank 1, 2 or 3")
    reached = {}
    for point in points:
        scores = affine(rows, point)
        if not all(scores):
            raise ArithmeticError("witness on boundary")
        reached[label(scores)] = {"point": point, "scores": scores}
    if len(reached) != cap(d) or (d == 2 and "+++" in reached):
        raise ArithmeticError("incomplete rank witness")
    return {
        "forms": rows,
        "witnesses": reached,
        "missing": sorted(set(NAMES) - set(reached)),
    }


def evaluate(reports):
    denom, table = likelihoods(reports)
    individual, joint = integrate(table)
    unit = denom**3
    bayes = Q(sum(max(pair) for pair in table.values()), denom)
    if Q(individual[FULL], 3 * unit) != bayes or Q(joint[FULL], unit) != bayes**3:
        raise ArithmeticError("factorized Bayes check failed")
    by_rank = {}
    for d in (1, 2, 3):
        masks = [m for m in range(1, FULL + 1) if m.bit_count() <= cap(d)]
        by_rank[str(d)] = {
            "cap": cap(d),
            **summary(individual, joint, unit, masks),
            **witness(d),
        }
    return {
        "report_groups": reports,
        "observation_combinations": len(table) ** 3,
        "unit_per_condition": denom,
        "joint_unit": unit,
        "individual_unit": 3 * unit,
        "channels": [
            {"counts": c, "minus": m, "plus": p, "bayes": "+" if p >= m else "-"}
            for c, (m, p) in table.items()
        ],
        "bayes": {"individual": bayes, "joint": bayes**3},
        "by_rank": by_rank,
        "by_exact_size": {
            str(n): summary(
                individual,
                joint,
                unit,
                [m for m in range(1, FULL + 1) if m.bit_count() == n],
            )
            for n in range(1, 9)
        },
        "raw_totals": [
            {"codes": signs(m), "individual": individual[m], "joint": joint[m]}
            for m in range(1, FULL + 1)
        ],
    }


def main():
    return {
        **evaluate(REPORTS),
        "boundary_proof": "Take one point per attained pattern. Shift all intercepts upward by the same positive epsilon smaller than every nonzero negative magnitude at these finitely many points. Zeros become strict positives, while all negatives stay negative. If there are no negatives any positive shift suffices. The rank is unchanged.",
        "region_proof": "Restrict to the span of the normals. Each new hyperplane splits at most the number of regions induced on it by earlier planes. With R(0,d)=R(n,0)=1, Pascal recursion bounds R(n,d) by the sum of binomial coefficients through degree d. Each strict pattern has a convex region. The witnesses attain the bounds.",
        "scope": "Every nonempty codebook up to the cap is allowed, including ones that might not be realizable. The code can be selected arbitrarily for each observed triple and separately for each objective. These upper bounds are not assertions about fitted models or linear accumulators. Individual is mean per bit.",
    }


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, default=str))
