"""Rank distinct list-program signatures and plan one diagnostic execution."""

from math import exp, fsum, isfinite, nextafter
from operator import index


def agreement(x, y):
    """One minus unit-cost edit distance divided by the longer list length."""
    if x == y:
        return 1.0
    if len(x) < len(y):
        x, y = y, x
    if not y:
        return 0.0
    row = list(range(len(y) + 1))
    for i, left in enumerate(x, 1):
        diag = row[0]
        row[0] = i
        for j, right in enumerate(y, 1):
            up = row[j]
            row[j] = min(diag + (left != right), row[j - 1] + 1, up + 1)
            diag = up
    return 1.0 - row[-1] / len(x)


def _width(signatures):
    if not signatures:
        raise ValueError("no candidate programs")
    width = len(signatures[0])
    if width < 2 or any(len(s) != width for s in signatures):
        raise ValueError("each signature must cover the same rows and two targets")
    if any(not isinstance(row, tuple) for s in signatures for row in s):
        raise ValueError("expected a tuple for each output list")
    return width


def _probe(value, start, stop):
    try:
        j = index(value)
    except TypeError as exc:
        raise ValueError("expected an absolute probe index") from exc
    if isinstance(value, bool) or not start <= j < stop:
        raise ValueError("probe outside the allowed rows")
    return j


def weights(signatures, history, extra=None):
    """Relative evidence scores. The optional probe uses an absolute row index."""
    stop = _width(signatures) - 2
    if not 0 < len(history) <= stop or any(not isinstance(y, tuple) for y in history):
        raise ValueError("expected a nonempty history disjoint from both targets")
    evidence = [(i, y, 3, 2) for i, y in enumerate(history)]
    if extra is not None:
        if (
            not isinstance(extra, tuple)
            or len(extra) != 2
            or not isinstance(extra[1], tuple)
        ):
            raise ValueError("expected a probe index and an observed output tuple")
        evidence.append((_probe(extra[0], len(history), stop), extra[1], 8, 3))
    scores = [
        fsum(a * (s[i] == y) + b * agreement(s[i], y) for i, y, a, b in evidence)
        for s in signatures
    ]
    peak = max(scores)
    smallest = nextafter(0.0, 1.0)
    return [max(smallest, exp(v - peak)) for v in scores]


def _check(signatures, weights):
    width = _width(signatures)
    if len(weights) != len(signatures) or any(
        not isfinite(w) or w <= 0 for w in weights
    ):
        raise ValueError("expected one finite positive weight per candidate")
    return width


def predict(signatures, weights):
    """Return the highest-mass target pair, keeping the first pair on a tie."""
    _check(signatures, weights)
    masses = {}
    for s, w in zip(signatures, weights, strict=True):
        masses.setdefault((s[-2], s[-1]), []).append(w)
    return max(masses, key=lambda pair: fsum(masses[pair]))


def choose(signatures, weights, indices):
    """Pick among allowed probe rows by expected joint success after a reply.

    Each signature contains only its own program's simulated responses.
    The caller supplies eligible indices excluding previously observed rows.
    """
    stop = _check(signatures, weights) - 2
    probes = [_probe(i, 0, stop) for i in indices]
    if not probes or len(probes) != len(set(probes)):
        raise ValueError("expected distinct eligible probes")
    candidates = [
        (s, (s[-2], s[-1]), w) for s, w in zip(signatures, weights, strict=True)
    ]
    scores = []
    for i in probes:
        by_reply = {}
        for s, pair, w in candidates:
            by_reply.setdefault(s[i], {}).setdefault(pair, []).append(w)
        scores.append(
            fsum(max(map(fsum, groups.values())) for groups in by_reply.values())
        )
    best = max(scores)
    tolerance = 1e-12 * fsum(weights)
    return next(
        i for i, score in zip(probes, scores, strict=True) if best - score <= tolerance
    )
