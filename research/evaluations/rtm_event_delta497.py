"""Exact four-class delta writes and a separate episode-space control."""

from fractions import Fraction

Key = tuple[str, ...]
Episodes = list[tuple[Key, int]]
Vector = tuple[Fraction, ...]
Weights = dict[str, Vector]
Terms = list[tuple[Key, Vector]]
ZERO = (Fraction(0),) * 4


def _check_key(key):
    if (
        not isinstance(key, tuple)
        or not key
        or not all(isinstance(f, str) for f in key)
        or len(set(key)) != len(key)
    ):
        raise ValueError("expected a nonempty tuple of distinct string features")


def _check_label(label):
    if type(label) is not int or label not in range(4):
        raise ValueError("expected an integer class in 0..3")


def read(key: Key, W: Weights) -> Vector:
    """Read the sum of active rows. Scores need not be probabilities."""
    _check_key(key)
    scores = list(ZERO)
    for feature in key:
        row = W.get(feature, ZERO)
        for c in range(4):
            scores[c] += row[c]
    return tuple(scores)


def state(episodes: Episodes) -> Weights:
    """Replay writes in order, computing the common residual before mutating any row."""
    W: Weights = {}
    for key, label in episodes:
        _check_label(label)
        scores = read(key, W)
        step = Fraction(1, 2 * len(key))
        change = tuple(step * (int(c == label) - scores[c]) for c in range(4))
        for feature in key:
            row = W.get(feature, ZERO)
            W[feature] = tuple(row[c] + change[c] for c in range(4))
    return W


def dual(episodes: Episodes) -> Terms:
    """Solve for per-event coefficients by the lower triangular overlap recurrence."""
    terms: Terms = []
    for key, label in episodes:
        _check_key(key)
        _check_label(label)
        active = set(key)
        residual = [Fraction(c == label) for c in range(4)]
        for past, coeff in terms:
            overlap = len(active.intersection(past))
            if overlap:
                for c in range(4):
                    residual[c] -= overlap * coeff[c]
        terms.append((key, tuple(r / (2 * len(key)) for r in residual)))
    return terms


def external(key: Key, dual_list: Terms) -> Vector:
    """Compute scores from only the saved coefficients and exact feature overlaps."""
    _check_key(key)
    active = set(key)
    overlaps = [(len(active.intersection(past)), coeff) for past, coeff in dual_list]
    return tuple(
        sum((n * coeff[c] for n, coeff in overlaps if n), Fraction(0)) for c in range(4)
    )
