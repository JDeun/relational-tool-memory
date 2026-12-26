"""Exact common-score accuracy bounds via bipartite matching."""


def _matching(positive, negative, implies):
    """Find a maximum matching by augmenting alternating paths."""
    # Keep repeated intervals as distinct vertices, one per observation.
    edges = [
        [j for j, other in enumerate(negative) if implies(interval, other)]
        for interval in positive
    ]
    owner = {}

    def augment(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(positive)):
        augment(i, set())
    return len(owner)


def _dominates(a, b):
    return a[0] <= b[0] and a[1] <= b[1]


def _scaled(a, b):
    # Both upper endpoints are positive. Compare l/h after scaling to h=1.
    return a[1] * (-b[0]) <= b[1] * (-a[0])


def verify(pairs, targets) -> tuple[int, int, int]:
    """Maximize hits under free, monotone, and homogeneous monotone pooling.

    Each implication between opposed unanimous targets costs two hits at
    one endpoint. A minimum vertex cover removes all conflicts, and its
    size equals the maximum matching by König's theorem. The remaining
    signs extend to an upward set by closing the positive examples upward.
    Taking h on this set and l elsewhere realizes a monotone score. For
    homogeneity use the upward set on normalized intervals instead. Forced
    signs outside the selectable region respect both orders.
    """
    if (
        type(pairs) is not tuple
        or type(targets) is not tuple
        or len(pairs) != len(targets)
        or not 1 <= len(pairs) <= 8
    ):
        raise ValueError("Expected equally sized tuples of one to eight pairs")
    if any(
        type(pair) is not tuple
        or len(pair) != 2
        or any(type(x) is not int for x in pair)
        for pair in pairs + targets
    ):
        raise ValueError("Expected pairs of Python integers")
    positive, negative = [], []
    free = 0
    for margins, (a, b) in zip(pairs, targets, strict=True):
        if a not in (0, 1) or b not in (0, 1):
            raise ValueError("Targets must be binary")
        lo, hi = sorted(margins)
        if a != b:
            free += 1
        elif lo > 0 or hi <= 0:
            free += 2 * (a == (lo > 0))
        else:
            free += 2
            (positive if a else negative).append((lo, hi))
    monotone = free - 2 * _matching(positive, negative, _dominates)
    homogeneous = free - 2 * _matching(positive, negative, _scaled)
    return free, monotone, homogeneous
