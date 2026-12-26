"""Audit the path attention ceiling under symmetry of the three record slots.

The four weight groups compare query-to-record and record-to-record source
IDs, then the same two sets of context IDs. Permuting all three record slots
fixes exactly the weights constant within each group. Averaging each group
is the orthogonal projection onto this subspace.

Let a,b be the symmetric query-source and query-context weights. Let c be
the sum of the two within-record-set weights. A true path in a graph of k
parallel three-edge paths has score a+b+c. Taking both source endpoints
from different paths and a middle edge from one of them scores 2a+c.
The reflected construction at the context end scores 2b+c. In each case
there is exactly one internal source match and one internal context match.
There are k true paths and k(k-1) competitors of each kind, all with six
orders. By AM-GM, exp(2a+c)+exp(2b+c) >= 2 exp(a+b+c). Retaining only
these competitors in the softmax denominator bounds the true path mass by
1/(2k-1). Other triples can lower it. This bounds attention under symmetry
only, with no corresponding claim about classification accuracy.
"""

from functools import lru_cache
from itertools import permutations
from numbers import Integral

import numpy as np


@lru_cache(maxsize=2)
def _groups(k):
    # Each lane has a distinct internal source and context. The two ID
    # namespaces are compared separately, with zero denoting a query endpoint.
    edges = np.array(
        [edge for i in range(1, k + 1) for edge in ((0, i), (i, i), (i, 0))]
    )
    order = np.array(list(permutations(range(len(edges)), 3)))
    path = (order // 3 == order[:, :1] // 3).all(axis=1)
    triples = np.zeros((len(order), 4, 2), dtype=int)
    triples[:, 1:] = edges[order]
    i, j = np.triu_indices(4, k=1)
    equal = triples[:, i] == triples[:, j]
    bits = equal.transpose(0, 2, 1).reshape(-1, 12).astype(float)
    counts = bits.reshape(-1, 4, 3).sum(axis=2)
    true = (counts == (1, 1, 1, 1)).all(axis=1)
    source = (counts == (2, 1, 0, 1)).all(axis=1)
    context = (counts == (0, 1, 2, 1)).all(axis=1)
    if (
        not np.array_equal(true, path)
        or path.sum() != 6 * k
        or source.sum() != 6 * k * (k - 1)
        or context.sum() != 6 * k * (k - 1)
    ):
        raise ArithmeticError("Unexpected triple group counts")
    return bits, counts, path


def _mass(scores, path):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite attention score")
    with np.errstate(under="ignore"):
        weights = np.exp(scores - scores.max())
    return float(weights[path].sum() / weights.sum())


def audit(weight, paths):
    """Return slot spread, actual and projected path mass, and the AM-GM ceiling."""
    if not isinstance(paths, Integral) or paths not in (2, 3):
        raise ValueError("Expected two or three paths")
    w = np.asarray(weight)
    if (
        w.shape != (12,)
        or w.dtype not in (np.float32, np.float64)
        or not np.isfinite(w).all()
    ):
        raise ValueError("Expected twelve finite float32 or float64 weights")
    bits, counts, path = _groups(int(paths))
    w = w.astype(np.float64, copy=False)
    groups = w.reshape(4, 3)
    spread = float(np.ptp(groups, axis=1).max())
    # Center projected scores on the score of a true path before exponentiation.
    projected = _mass((counts - 1) @ groups.mean(axis=1), path)
    bound = 1.0 / (2 * int(paths) - 1)
    if projected > bound + 1e-12:
        raise ArithmeticError("The symmetric path mass exceeds its ceiling")
    return {
        "spread": spread,
        "mass": _mass(bits @ w, path),
        "symmetricMass": projected,
        "bound": bound,
    }
