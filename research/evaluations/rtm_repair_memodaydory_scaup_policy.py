"""SCAUP. Single-request choice using only estimates before the active check.

The caller supplies q=P(source B) after the shared passive observation.
The active request measures one latent bit through a symmetric error
channel. No other report, mode, answer or revised reading enters selection.
"""

from math import isfinite

ERROR = (0.0, 1 / 16, 1 / 8, 1 / 8)
COST = 1 / 64
TOL = 1e-12


def _prob(value):
    value = float(value)
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("expected finite probability")
    return value


def _parts(parts):
    a, b, off, on = parts
    return _prob(a), _prob(b), _prob(off), _prob(on)


def posterior(q, bit, error):
    """P(latent=1 | observed bit) for a binary symmetric channel."""
    q, error = _prob(q), _prob(error)
    if bit not in (0, 1):
        raise ValueError("expected binary report")
    likelihood = 1 - error if bit else error
    one = q * likelihood
    total = one + (1 - q) * (1 - likelihood)
    if not total:
        raise ValueError("impossible report")
    return one / total


def update(parts, q, action, bit):
    """Update only the tested prior. Stopping consumes no report."""
    values, q = _parts(parts), _prob(q)
    if action == 0:
        return values, q
    if action == 1:
        return values, posterior(q, bit, ERROR[1])
    if action not in (2, 3):
        raise ValueError("unknown request")
    j = action - 2
    p = posterior(values[j], bit, ERROR[action])
    return values[:j] + (p,) + values[j + 1 :], q


def mean(parts, q):
    """Apply the finish separately to each possible command, then mix."""
    a, b, off, on = _parts(parts)
    q = _prob(q)
    out_a = (1 - a) * off + a * on
    out_b = (1 - b) * off + b * on
    return (1 - q) * out_a + q * out_b


def fold(parts, q):
    """Equivalent direct expansion with one shared finish slope."""
    a, b, off, on = _parts(parts)
    q = _prob(q)
    return off + (on - off) * (a + q * (b - a))


def _hit(parts, q):
    p = mean(parts, q)
    return max(p, 1 - p)


def _score(parts, q, action):
    if action == 0:
        return _hit(parts, q)
    p = (q, parts[0], parts[1])[action - 1]
    err = ERROR[action]
    positive = p * (1 - err) + (1 - p) * err
    return (
        sum(
            weight * _hit(*update(parts, q, action, bit))
            for bit, weight in enumerate((1 - positive, positive))
        )
        - COST
    )


def select(parts, q, kind="internal"):
    """Prefer the smallest legal action within tolerance of the global best.

    All forced checks have the same price, hence their ranking also
    maximizes expected hits ignoring cost.
    """
    parts, q = _parts(parts), _prob(q)
    if kind == "stop":
        return 0
    if kind == "alwaysS":
        return 1
    first = {"alwaysCmd": 2, "alwaysBest": 1}.get(kind, 0)
    scored = [(action, _score(parts, q, action)) for action in range(first, 4)]
    best = max(value for _, value in scored)
    return next(action for action, value in scored if best - value <= TOL)
