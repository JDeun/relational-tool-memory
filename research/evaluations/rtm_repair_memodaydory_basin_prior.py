"""Exact BASIN prior over the next change, from the eight observed histories.

The returned coordinates are keep, invert, fresh and swap. An observable
transition may have more than one explanation even when both rules are known.
"""

from math import comb, gcd


def _rule(bits, n):
    if type(bits) is not str or len(bits) != 2 * (n + 1) or set(bits) - {"0", "1"}:
        raise ValueError("Expected two binary responses at zero and each singleton")
    # A setting contrast removes the independent baseline at its own input.
    effects = [int(bits[i] != bits[i + 1]) for i in range(0, len(bits), 2)]
    polarity = effects[0]
    mask = sum((e ^ polarity) << i for i, e in enumerate(effects[1:]))
    if mask.bit_count() not in (1, 2):
        raise ValueError("Expected a one- or two-variable rule")
    return mask, polarity


def _observations(row):
    if (
        not isinstance(row, dict)
        or type(row.get("n")) is not int
        or not 4 <= row["n"] <= 7
    ):
        raise ValueError("Expected 4 to 7 variables")
    n = row["n"]
    support = row.get("support")
    if not isinstance(support, (list, tuple)) or len(support) != 8:
        raise ValueError("Expected eight previous transitions")
    for pair in support:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Expected a pair of old and new basis strings")
        h, p = _rule(pair[0], n)
        j, q = _rule(pair[1], n)
        if h == j:
            kind = p ^ q
        elif p == q and not h & j and h.bit_count() == j.bit_count():
            kind = 3
        else:
            kind = 2
        yield kind, h.bit_count()


def counts(row):
    """Count keep-like, invert-like, other and swap-like observations."""
    hits = [0] * 4
    for kind, _ in _observations(row):
        hits[kind] += 1
    return tuple(hits)


def weights(row, peak):
    """Return coprime integer masses for the next mode, marginalizing dominance."""
    if type(peak) is not int or peak < 1:
        raise ValueError("Expected a positive integer dominance weight")
    posterior = [1] * 4
    for kind, k in _observations(row):
        # Old-rule and baseline probabilities cancel. Fresh can produce *every*
        # new rule with probability 1/F. A compatible canonical change adds
        # likelihood 1/C, where only swap has more than one possible outcome.
        likelihood = [0, 0, 1, 0]
        if kind != 2:
            n = row["n"]
            likelihood[2] = comb(n - k, k) if kind == 3 else 1
            likelihood[kind] = 2 * (n + comb(n, 2))
        total = sum(likelihood)
        for dominant, mass in enumerate(likelihood):
            posterior[dominant] *= total + (peak - 1) * mass
    # The next mode shares the hidden dominant with the history. All factors
    # of (peak + 3) and the uniform prior are common to the four coordinates.
    total = sum(posterior)
    predictive = [total + (peak - 1) * w for w in posterior]
    divisor = gcd(*predictive)
    return tuple(w // divisor for w in predictive)
