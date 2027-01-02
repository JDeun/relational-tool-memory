"""Direct inference for a four-way cause and unknown polarity.

One fair, independent baseline bit belongs to each input, including its
nuisance bit. A complete pair fixes an effect. A singleton can be explained
by any cause and contributes only to the baseline for its own input.
"""

from fractions import Fraction

_TARGETS = (3, 5, 6, 9, 10, 12)


def _integer(v, upper):
    if type(v) is not int or not 0 <= v < upper:
        raise ValueError(f"Expected a plain integer in [0,{upper})")
    return v


def _effect(u, cause):
    j, polarity = cause
    return polarity ^ ((u >> j) & 1)


def _condition(x, records):
    if _integer(x, 16) not in _TARGETS:
        raise ValueError("Expected a balanced target")
    seen = {}
    try:
        for u, s, y in records:
            _integer(u, 32)
            _integer(s, 2)
            _integer(y, 2)
            if u == x and s == 1:
                raise ValueError("Target outcome is forbidden")
            if (u, s) in seen:
                raise ValueError("Duplicate observation")
            seen[u, s] = y
    except TypeError as exc:
        raise ValueError("Expected observation triples") from exc

    pairs = {
        u: y ^ seen[u, 1] for (u, s), y in seen.items() if s == 0 and (u, 1) in seen
    }
    # Every consistent cause fixes one g[u] for each distinct observed u.
    # Their likelihoods therefore coincide under the fair baseline prior.
    causes = tuple(
        (j, p)
        for j in range(4)
        for p in (0, 1)
        if all(_effect(u, (j, p)) == h for u, h in pairs.items())
    )
    if not causes:
        raise ValueError("Contradictory observations")
    return seen, causes


def posterior(x, records):
    """Return target success and effect probabilities under eight equal priors."""
    seen, causes = _condition(x, records)
    effect = sum(_effect(x, c) for c in causes)
    anchor = seen.get((x, 0))
    count = len(causes)
    hits = count - effect if anchor == 1 else effect
    return {
        "prob": 0.5 if anchor is None else hits / count,
        "causes": causes,
        "effect": effect / count,
    }


def choose(x, records, options):
    """Choose a fresh pair minimizing expected target entropy, ties by input ID."""
    seen, causes = _condition(x, records)
    try:
        candidates = tuple(_integer(u, 32) for u in options)
    except TypeError as exc:
        raise ValueError("Expected candidate inputs") from exc
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("Expected distinct nonempty candidates")
    if any(u == x or (u, 0) in seen or (u, 1) in seen for u in candidates):
        raise ValueError("Candidate must be a fresh nontarget input")
    anchor = seen.get((x, 0))
    if anchor is None:
        # No other intervention can reveal the independent target baseline.
        return min(candidates)

    def rank(u):
        cells = [[0, 0], [0, 0]]
        for cause in causes:
            cells[_effect(u, cause)][anchor ^ _effect(x, cause)] += 1
        # log2(ratio) equals the conditional entropy times len(causes).
        # Integer powers and fractions ensure exact ties (including 0**0 = 1).
        ratio = Fraction(1)
        for a, b in cells:
            ratio *= Fraction((a + b) ** (a + b), a**a * b**b)
        return ratio, u

    return min(candidates, key=rank)
