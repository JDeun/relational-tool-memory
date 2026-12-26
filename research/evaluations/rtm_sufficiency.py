"""R764. Finite counterexample for updating compressed memory after a provenance signal."""

import json
from fractions import Fraction as F


def distribution(q):
    return tuple((q if mask & 1 else 1 - q) / 8 for mask in range(16))


def combine(p, a, c):
    return tuple(p * x + (1 - p) * y for x, y in zip(a, c, strict=True))


def brier(f, q):
    return q * (1 - f) ** 2 + (1 - q) * f**2


def prove():
    prior = F(1, 2)
    good = F(4, 5)
    worlds = [(distribution(q), distribution(1 - q)) for q in (good, 1 - good)]
    memory = combine(prior, *worlds[0])
    assert memory == combine(prior, *worlds[1]) == tuple([F(1, 16)] * 16)
    results = []
    risks = [F(), F()]
    for positive in (False, True):
        a, b = (good, 1 - good) if positive else (1 - good, good)
        chance = prior * a + (1 - prior) * b
        updated = prior * a / chance
        assert chance == prior
        outcomes = []
        for valid, invalid in worlds:
            joint = combine(updated, valid, invalid)
            contrast = tuple(x - y for x, y in zip(valid, invalid, strict=True))

            def replay(p, delta=contrast):
                return tuple(m + (p - prior) * d for m, d in zip(memory, delta, strict=True))

            assert replay(updated) == joint and replay(prior) == memory
            assert replay(1 - updated) == combine(1 - updated, valid, invalid)
            outcomes.append(sum(joint[1::2]))
        best = sum(outcomes) / 2
        assert best == F(1, 2) and set(outcomes) == {F(8, 25), F(17, 25)}
        for q in outcomes:
            risks[0] += chance / 2 * brier(best, q)
            risks[1] += chance / 2 * brier(q, q)
        results.append(
            {
                "signal": positive,
                "updatedTrust": str(updated),
                "worldForecasts": list(map(str, outcomes)),
                "pooled": str(best),
            }
        )
    assert risks[0] - risks[1] == F(81, 2500)
    return {
        "run": 764,
        "examples": results,
        "memory": list(map(str, memory)),
        "compressedRisk": str(risks[0]),
        "contrastRisk": str(risks[1]),
        "excessRisk": str(risks[0] - risks[1]),
        "retractionAndCorrection": True,
    }


if __name__ == "__main__":
    print(json.dumps(prove(), sort_keys=True, indent=2))
