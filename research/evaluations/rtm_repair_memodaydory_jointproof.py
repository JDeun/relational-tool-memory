"""Exact Bellman audit of joint cache and known-answer probe allocation."""

from fractions import Fraction
from functools import cache
from math import lcm, prod

from rtm_repair_memodaycopyplan_data import local

_REGIMES = ((1, 12), (12, 1))
_COPIES = (Fraction(0), Fraction(1, 2), Fraction(1))
_START = (0,) * 7


def _priors():
    """Relative posterior masses of linked, independent and reversed controls."""
    agreement = [Fraction(0)] * 3
    for q, e in _REGIMES:
        target_clean = Fraction(32 - e, 32) ** 3
        other_clean = Fraction(32 - q, 32) ** 3
        # An independent round chooses its own error rate ONCE for all three
        # probes. Average complete transcript probabilities, not error rates.
        controls = target_clean, (target_clean + other_clean) / 2, other_clean
        for j, clean in enumerate(controls):
            agreement[j] += (
                target_clean * clean + (1 - target_clean) * (1 - clean)
            ) / 2
    for h in range(9):
        # The binomial coefficient and uniform prior cancel for a fixed count.
        weights = [p**h * (1 - p) ** (8 - h) for p in agreement]
        common = lcm(*(w.denominator for w in weights))
        yield tuple(int(w * common) for w in weights)
    yield (1, 0, 0)


def _sites():
    # Give every site, including an unobserved one, the same denominator.
    models = [local(rho, regime) for regime in _REGIMES for rho in _COPIES]
    scale = lcm(*(p.denominator for rows in models for row in rows for p in row))
    return tuple(
        tuple((int((u + v) * scale), int(v * scale)) for u, v in rows)
        for rows in models
    )


def _likelihood(models, counts):
    """Integer joint masses of one ordered transcript and each site's flip."""
    result = [[0] * 7 for _ in _REGIMES]
    for i, model in enumerate(models):
        pooled = result[i // len(_COPIES)]
        weight = prod(t**n for n, (t, _) in zip(counts, model, strict=True))
        if not weight:
            continue
        pooled[0] += weight
        for j, (n, (total, flip)) in enumerate(zip(counts, model, strict=True), 1):
            if n:
                pooled[j] += (weight // total) * flip
    return result


def _controls(prior, passed, failed):
    linked, independent, reversed_link = prior

    def mass(error):
        return (32 - error) ** passed * error**failed * 32 ** (3 - passed - failed)

    # Doubling all masses avoids a half factor for the independent latent coin.
    return tuple(
        (2 * linked + independent) * mass(e)
        + (2 * reversed_link + independent) * mass(q)
        for q, e in _REGIMES
    )


def _branches(state):
    for action in range(4):
        if action == 3 and sum(state[5:]) == 3:
            continue
        if action in (1, 2) and not state[action - 1]:
            continue
        # A second cache probe converts one singleton into one unordered pair.
        # The two possible observations remain distinct ordered transcripts.
        left = list(state)
        if action in (1, 2):
            left[action - 1] -= 1
        right = left.copy()
        offset = (0, 2, 3, 5)[action]
        left[offset] += 1
        right[offset + 1] += 1
        yield action, tuple(left), tuple(right)


def _levels():
    levels = [{_START}]
    for _ in range(8):
        levels.append(
            {
                child
                for s in levels[-1]
                for _, left, right in _branches(s)
                for child in (left, right)
            }
        )
    return levels


def verify(table):
    """Certify every legal state, including those off each preferred path."""
    levels = _levels()
    if len(table) != 10 * sum(map(len, levels)):
        raise ValueError("Unexpected number of joint policy entries")
    models = _sites()

    @cache
    def targets(counts):
        return _likelihood(models, counts)

    roots = []
    for h, prior in enumerate(_priors()):
        mass, hits = {}, {}
        for depth in range(8, -1, -1):
            for s in levels[depth]:
                counts = (32 - sum(s[:5]), *s[:5])
                low, high = targets(counts)
                a, b = _controls(prior, *s[5:])
                total = a * low[0] + b * high[0]
                if total <= 0:
                    raise ArithmeticError("Reachable state has zero probability")
                mass[s] = total
                if depth == 8:
                    marked = [a * low[j] + b * high[j] for j in range(1, 7)]
                    bits = tuple(int(2 * x > total) for x in marked)
                    hits[s] = sum(
                        n * max(x, total - x)
                        for n, x in zip(counts, marked, strict=True)
                    )
                    expected = (-1, bits)
                else:
                    # Absolute root-to-leaf weights make each action value an
                    # integer sum. Ascending action order resolves ties.
                    best = -1
                    for action, left, right in _branches(s):
                        if mass[left] + mass[right] != total:
                            raise ArithmeticError("Children do not partition state")
                        reward = hits[left] + hits[right]
                        if reward > best:
                            best, expected = reward, (action, ())
                    hits[s] = best
                if table.get((h, s)) != expected:
                    raise ValueError(
                        f"Incorrect joint decision at history {h}, state {s}"
                    )
        roots.append(float(Fraction(hits[_START], mass[_START])))
    return {"verified": True, "states": len(table), "rootHits": roots}
