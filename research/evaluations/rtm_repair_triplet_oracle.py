"""Exact latent sign enumeration for missing links with two or three paths."""

from fractions import Fraction
from functools import lru_cache
from itertools import product
from numbers import Integral


def _count(paths):
    if not isinstance(paths, Integral) or paths not in (2, 3):
        raise ValueError("Expected two or three paths")
    return int(paths)


@lru_cache(maxsize=2)
def _distribution(paths):
    width = 3 * paths
    size = 1 << width
    mass = [0] * size
    good = [0] * size
    # Index each bit pattern by the number of flipped historical reports.
    # Each unflipped report contributes a likelihood numerator of 19 over 20.
    weight = [19 ** (width - flips.bit_count()) for flips in range(size)]
    latent_count = 2 * (paths + 1)
    for latent in product((-1, 1), repeat=latent_count):
        sources = latent[: paths + 1]
        contexts = latent[paths + 1 :]
        clean = 0
        for i in range(1, paths + 1):
            for a, b in ((0, i), (i, i), (i, 0)):
                clean = 2 * clean + int(sources[a] == contexts[b])
        next_correct = 19 if sources[0] == contexts[0] else 1
        for observed in range(size):
            likelihood = weight[clean ^ observed]
            mass[observed] += likelihood
            good[observed] += likelihood * next_correct

    denominator = (1 << latent_count) * 20**width
    return {
        signs: (Fraction(mass[i], denominator), Fraction(good[i], 20 * mass[i]))
        for i, signs in enumerate(product((-1, 1), repeat=width))
    }


def distribution(paths):
    """Return a fresh mapping of sign histories to mass and report reliability."""
    return _distribution(_count(paths)).copy()


@lru_cache(maxsize=2)
def _optimum(paths):
    buy = error = Fraction(0)
    fee = Fraction(1, 25)
    for mass, p in _distribution(paths).values():
        # Given the balanced target, seeing the raw direction leaves p unchanged.
        # For each possible verifier output choose the more likely target.
        skip = min(p, 1 - p)
        inspect = (min(9 * p, 1 - p) + min(p, 9 * (1 - p))) / 10
        if inspect + fee < skip:
            buy += mass
            error += mass * inspect
        else:
            error += mass * skip
    return {"buy": buy, "error": error, "cost": error + fee * buy}


def optimum(paths):
    """Return exact purchase rate, final error and total cost per request."""
    return _optimum(_count(paths)).copy()
