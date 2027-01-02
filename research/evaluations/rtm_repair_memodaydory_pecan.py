"""PECAN. Separate device hypotheses by exact distributions of D, not samples."""

import json
from fractions import Fraction
from itertools import combinations, product
from math import comb

SIGNS = (-1, 1)
HYPOTHESES = tuple("".join(bits) for bits in product("01", repeat=3))
Setting = tuple[int, ...]
Table = dict[Setting, dict[str, Fraction]]


def likelihood(hypothesis: str, setting: Setting) -> Fraction:
    """Return P(D=+1). A three-coordinate setting hides E and U."""
    if len(setting) == 3:
        x, y, s = setting
        return (
            likelihood(hypothesis, (x, y, -1, s))
            + 3 * likelihood(hypothesis, (x, y, 1, s))
        ) / 4

    x, y, e, s = setting
    r, b, c = map(int, hypothesis)
    role = (x, y)[r]
    return Fraction(16 + 5 * role + 2 * b + 6 * role * e * s**c, 32)


def settings_for(regime: str) -> list[Setting]:
    if regime == "uncontrolled_e":
        return list(product(SIGNS, repeat=3))
    if regime == "passive":
        return list(product(SIGNS, SIGNS, SIGNS, (1,)))
    if regime == "x_equals_y":
        return [(x, x, e, s) for x, e, s in product(SIGNS, repeat=3)]
    if regime == "full":
        return list(product(SIGNS, repeat=4))
    raise ValueError(regime)


def summarize(table: Table) -> dict:
    """Find every smallest design separating all observable equivalence classes."""
    settings = sorted(table)
    hypotheses = sorted(table[settings[0]])
    groups: dict[tuple[Fraction, ...], list[str]] = {}
    for h in hypotheses:
        signature = tuple(table[setting][h] for setting in settings)
        groups.setdefault(signature, []).append(h)

    # Each pair of distinct signatures must differ on at least one selected row.
    pairs = list(combinations(groups, 2))
    for size in range(len(settings) + 1):
        designs = [
            indices
            for indices in combinations(range(len(settings)), size)
            if all(any(a[i] != b[i] for i in indices) for a, b in pairs)
        ]
        if designs:
            break

    first = designs[0]
    gaps = [[abs(a[i] - b[i]) for i in first] for a, b in pairs]
    inseparable = sum(comb(len(group), 2) for group in groups.values())
    return {
        "setting_count": len(settings),
        "class_count": len(groups),
        "groups": list(groups.values()),
        "separable_pairs": comb(len(hypotheses), 2) - inseparable,
        "inseparable_pairs": inseparable,
        "minimum_size": len(first),
        "minimum_design_count": len(designs),
        "design": [settings[i] for i in first],
        "min_nonzero_gap": str(min(g for row in gaps for g in row if g))
        if gaps
        else None,
        "min_pair_linf_gap": str(min(map(max, gaps))) if gaps else None,
        "likelihoods": [
            {
                "setting": setting,
                "p_positive": {h: str(table[setting][h]) for h in hypotheses},
            }
            for setting in settings
        ],
    }


def evaluate() -> dict:
    regimes = {}
    for regime in ("full", "passive", "x_equals_y", "uncontrolled_e"):
        table = {
            setting: {h: likelihood(h, setting) for h in HYPOTHESES}
            for setting in settings_for(regime)
        }
        regimes[regime] = summarize(table)
    return {
        "experiment": "PECAN",
        "registration": "8e55710c1",
        "hypothesis_order": "rbc",
        "setting_order": {
            "controlled": ["X", "Y", "E", "s"],
            "uncontrolled_e": ["X", "Y", "s"],
        },
        "regimes": regimes,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, sort_keys=True))
