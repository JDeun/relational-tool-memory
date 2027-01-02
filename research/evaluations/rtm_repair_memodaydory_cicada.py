"""CICADA. Exact filtering and selective observation in a binary switching group."""

import json
from fractions import Fraction as Q
from itertools import pairwise, product

SIGNS = (-1, 1)
RESPONSES = (-1, 0, 1)
RATES = (Q(0), Q(1, 4), Q(1, 2), Q(3, 4))
KAPPA = Q(1, 2)


def mass_filter(observed, rates=RATES):
    """Return posterior rate masses and signed masses for the next group."""
    pairs = [(Q(1, len(rates)), Q(0)) for _ in rates]
    for z in observed:
        # None is a skipped action, 0 is a paid but uninformative observation.
        # The common factor C is 1, 1/2 or 1/4 and cancels across rates.
        b = Q(0) if z is None else KAPPA * z
        raw = [
            (w + b * s, (1 - 2 * h) * (s + b * w))
            for (w, s), h in zip(pairs, rates, strict=True)
        ]
        total = sum(w for w, _ in raw)
        pairs = [(w / total, s / total) for w, s in raw]
    return pairs


def emit(z, group):
    """Direct probability law including the no-information outcome."""
    if z is None:
        return Q(1)
    if z == 0:
        return Q(1, 2)
    return (1 + KAPPA) / 4 if z == group else (1 - KAPPA) / 4


def latent(n, h):
    """Enumerate n observed groups and the next unobserved group."""
    for path in product(SIGNS, repeat=n + 1):
        prob = Q(1, 2)
        for left, right in pairwise(path):
            prob *= h if left != right else 1 - h
        if prob:
            yield path, prob


def joint(observed, h):
    """Marginalize every latent path without using signed filtering."""
    by_sign = {-1: Q(), 1: Q()}
    for path, prob in latent(len(observed), h):
        for z, group in zip(observed, path[:-1], strict=True):
            prob *= emit(z, group)
        by_sign[path[-1]] += prob
    return by_sign


def exhaustive(observed, rates=RATES):
    parts = [joint(observed, h) for h in rates]
    total = sum(sum(d.values()) for d in parts)
    return [(sum(d.values()) / total, (d[1] - d[-1]) / total) for d in parts]


def survey(h, selected):
    """Only request the third response when authorized by the observed prefix."""
    paid = used = moment = Q()
    for path, prob in latent(3, h):
        for x, y in product(RESPONSES, repeat=2):
            if selected and not (x == y != 0):
                continue
            prefix = prob * emit(x, path[0]) * emit(y, path[1])
            paid += prefix
            for z in SIGNS:
                if y == 0:
                    continue
                mass = prefix * emit(z, path[2])
                used += mass
                moment += mass * y * z
    correlation = moment / used
    return {
        "third_check": str(paid),
        "adjacent_nonzero": str(used),
        "correlation": str(correlation),
        "naive_flip": str((1 - correlation / KAPPA**2) / 2),
    }


def audit():
    equal = uninformative = 0
    prior = [(Q(1, len(RATES)), Q())] * len(RATES)
    for observed in product((None, *RESPONSES), repeat=4):
        exact = exhaustive(observed)
        if mass_filter(observed) != exact:
            raise ArithmeticError("signed posterior differs from path enumeration")
        equal += 1
        if not any(observed):
            if exact != prior:
                raise ArithmeticError("unexpected evidence")
            uninformative += 1

    aliases = 0
    for offset in (0, 1):
        for reports in product(RESPONSES, repeat=3):
            log = [None] * 6
            log[offset::2] = reports
            # Compare evidence for h, not the conditional sign of a skipped group.
            left, right = (sum(joint(log, h).values()) for h in (Q(1, 4), Q(3, 4)))
            if left != right:
                raise ArithmeticError("alternate observations distinguish mirror rates")
            aliases += 1
    h = Q(1, 4)
    return {
        "rates": list(map(str, RATES)),
        "next_group_posteriors_checked": equal,
        "uninformative_logs": uninformative,
        "alternating_alias_logs": aliases,
        "two_agreements_mass": [str(w) for w, _ in mass_filter([1, 1])],
        "conditional_sign_correlation": str(KAPPA),
        "true_flip": str(h),
        "unrestricted": survey(h, False),
        "selected": survey(h, True),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
