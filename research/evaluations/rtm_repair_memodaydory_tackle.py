"""TACKLE. One bit before versus after identifying the requested relation."""

import json
from collections import Counter
from itertools import product

BITS = (0, 1)
INPUTS = tuple(product(BITS, repeat=2))
# Rows are 00, 01, 10, 11. Columns are A, B, XOR, AND.
TARGETS = ((0, 0, 0, 0), (0, 1, 1, 0), (1, 0, 1, 0), (1, 1, 0, 1))


def errors(encoder, decoder):
    """Decoder entries 2*j and 2*j+1 correspond to the two codes for mode j."""
    return tuple(
        sum(
            decoder[2 * j + code] != row[j]
            for code, row in zip(encoder, TARGETS, strict=True)
        )
        for j in range(4)
    )


def majority_errors(encoder):
    """Independently count each cell's minority, including ties and empty cells."""
    counts = [Counter(), Counter()]
    sizes = Counter(encoder)
    for code, (a, b) in zip(encoder, INPUTS, strict=True):
        for mode, bit in enumerate((a, b, a ^ b, a & b)):
            counts[code][mode] += bit
    return tuple(
        sum(min(counts[c][j], sizes[c] - counts[c][j]) for c in BITS) for j in range(4)
    )


def weights(total):
    for a in range(total + 1):
        for b in range(total - a + 1):
            for x in range(total - a - b + 1):
                yield a, b, x, total - a - b - x


def proposed_errors(weight):
    a, b, x, c = weight
    s = a + b + x
    return min(s, 2 * (s - max(a, b, x)) + c)


def cost(weight, vector):
    a, b, x, c = weight
    u, v, w, z = vector
    return a * u + b * v + x * w + c * z


def weighted_checks(by_encoder):
    # Group only identical error vectors. No weighting, decoder or encoder is
    # excluded by a dominance or a positivity assumption.
    majorities = {enc: majority_errors(enc) for enc in by_encoder}
    minima = Counter()
    cases = concentrated = 0
    for weight in weights(16):
        best = min(cost(weight, v) for v in majorities.values())
        for enc, vectors in by_encoder.items():
            exhaustive = min(cost(weight, v) for v in vectors)
            if exhaustive != cost(weight, majorities[enc]):
                raise ArithmeticError(("majority", weight, enc))
        if best != proposed_errors(weight):
            raise ArithmeticError(("weighted minimum", weight, best))
        minima[best] += 1
        cases += 1
        concentrated += max(weight) == 16
    if cases != 969 or concentrated != 4:
        raise ArithmeticError("Incomplete simplex")
    return {
        "weightSum": 16,
        "denominator": 64,
        "weights": cases,
        "singleModeWeights": concentrated,
        "encoderMajorityChecks": cases * len(by_encoder),
        "minimumErrorCounts": {str(k): v for k, v in sorted(minima.items())},
    }


def direct(a, b, mode):
    if mode < 2:
        return (a, b)[mode]
    if mode == 2:
        return a + b - 2 * a * b
    return a * b


def controls():
    """All arms have both inputs until the stated point of compression."""
    early = preserved = conditional = 0
    for a, b in INPUTS:
        code = 2 * a + b
        for mode, target in enumerate(TARGETS[code]):
            bit = (a, b, a ^ b, a & b)[mode]  # Request available before encoding.
            early += bit == target
            preserved += (
                ((0b1100, 0b1010, 0b0110, 0b1000)[mode] >> code) & 1
            ) == target
            conditional += direct(a, b, mode) == target
    if (early, preserved, conditional) != (16, 16, 16):
        raise ArithmeticError("Lossless control failed")
    return {
        "selectBeforeEncoding": early,
        "twoBit": preserved,
        "conditionalDirect": conditional,
    }


def report():
    scores = Counter()
    vectors = {}
    for encoder in product(BITS, repeat=4):
        vectors[encoder] = set()
        for decoder in product(BITS, repeat=8):
            v = errors(encoder, decoder)
            scores[16 - sum(v)] += 1
            vectors[encoder].add(v)
    best = max(scores)
    winners = [enc for enc, vs in vectors.items() if min(map(sum, vs)) == 16 - best]
    if best != 13 or winners != [(0, 0, 0, 1), (1, 1, 1, 0)] or scores.total() != 4096:
        raise ArithmeticError((best, winners, scores.total()))
    return {
        "uniform": {
            "questions": 16,
            "encoderDecoderPairs": scores.total(),
            "oneBitBest": best,
            "optimalEncoders": winners,
            "oneBitHitCounts": {str(k): v for k, v in sorted(scores.items())},
            **controls(),
        },
        "weighted": weighted_checks(vectors),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
