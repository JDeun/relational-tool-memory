"""LONGFIN. Exact finite response tables for unit-noise linear observations.

For real inputs and real-valued predictions, queries spanning R^3 recover
the current mean. Even if only the next prediction is exposed, observing
x=0 leaves the mean unchanged. Differencing predictions at y=1 and y=0
then recovers K(x)=P x/(1+x^T P x). For each direction v, K(t v)/t tends
to P v as t tends to zero. Thus all entries of P are distinguishable.

The finite alphabet below also suffices: e_i sees P_ii/(1+P_ii) as the
i-th coordinate of K(e_i), so the scale and hence the column are known.
This concerns exact expected values. It gives no floating-point storage
bound and need not hold for sign-only decisions or restricted queries.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product

AXES = range(3)
BASIS = tuple(tuple(int(i == j) for i in AXES) for j in AXES)
QUERIES = BASIS + tuple(
    tuple(a + b for a, b in zip(x, y)) for x, y in combinations(BASIS, 2)
)
OBS = tuple(product(QUERIES, (-1, 0, 1)))
PRIOR = ((Q(),) * 3, BASIS)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def matvec(a, v):
    return tuple(dot(row, v) for row in a)


def revise(state, observation, remove=False):
    """Rank-one update or downdate given the original sample itself."""
    mu, p = state
    x, y = observation
    px = matvec(p, x)
    den = 1 + (-1 if remove else 1) * dot(x, px)
    if den <= 0:
        raise ValueError("cannot remove this precision contribution")
    gain = tuple(Q(-v if remove else v, den) for v in px)
    residual = y - dot(x, mu)
    result = tuple(mu[i] + gain[i] * residual for i in AXES)
    cov = tuple(tuple(p[i][j] - gain[i] * px[j] for j in AXES) for i in AXES)
    return result, cov


def batch(history):
    """Independent normal equations using the symmetric 3x3 adjugate."""
    precision = tuple(
        tuple(int(i == j) + sum(x[i] * x[j] for x, _ in history) for j in AXES)
        for i in AXES
    )
    rhs = tuple(sum(x[i] * y for x, y in history) for i in AXES)
    (a, b, c), (_, d, e), (_, _, f) = precision
    adj = (
        (d * f - e * e, c * e - b * f, b * e - c * d),
        (c * e - b * f, a * f - c * c, b * c - a * e),
        (b * e - c * d, b * c - a * e, a * d - b * b),
    )
    det = dot(precision[0], adj[0])
    if det <= 0:
        raise ArithmeticError("precision must be positive definite")
    covariance = tuple(tuple(Q(v, det) for v in row) for row in adj)
    return matvec(covariance, rhs), covariance


def signs(values):
    return tuple(1 if v >= 0 else -1 for v in values)


def recover(current, future):
    """Invert only the published finite values, without seeing the history."""
    width = len(QUERIES)
    mu = current[:3]
    columns = []
    for i, x in enumerate(BASIS):
        left = OBS.index((x, 0)) * width
        right = OBS.index((x, 1)) * width
        gain = tuple(future[right + j] - future[left + j] for j in AXES)
        scale = 1 - gain[i]
        if scale <= 0:
            raise ArithmeticError("invalid gain")
        columns.append(tuple(g / scale for g in gain))
        if any(future[left + j] != mu[j] - gain[j] * mu[i] for j in AXES):
            raise ArithmeticError("invalid mean at zero receipt")
    return mu, tuple(zip(*columns))


def tables(history):
    state = revise(revise(PRIOR, history[0]), history[1])
    if state != batch(history):
        raise ArithmeticError("history update")
    current = matvec(QUERIES, state[0])
    future = []
    for obs in OBS:
        new = revise(state, obs)
        if new != batch((*history, obs)):
            raise ArithmeticError("next observation")
        future.extend(matvec(QUERIES, new[0]))
    future = tuple(future)
    if recover(current, future) != state:
        raise ArithmeticError("table inversion")
    remaining = revise(state, history[0], remove=True)
    if remaining != batch(history[1:]) or revise(remaining, history[0]) != state:
        raise ArithmeticError("remove and reapply")
    return state, current, future, remaining


def witness(histories, rows, delete):
    """Prefer strictly opposite nonzero signs over a threshold tie."""
    fallback = None
    for i, j in combinations(range(len(histories)), 2):
        a, b = rows[i], rows[j]
        if delete:
            if a[0] != b[0]:
                continue
            left, right = (matvec(QUERIES, row[3][0]) for row in (a, b))
        else:
            if a[1] != b[1] or a[0] == b[0]:
                continue
            left, right = a[2], b[2]
        for index, (u, v) in enumerate(zip(left, right, strict=True)):
            if (u >= 0) == (v >= 0):
                continue
            pos, q = divmod(index, len(QUERIES))
            sample = {
                "histories": [histories[i], histories[j]],
                "before": [a[0], b[0]],
                "query": QUERIES[q],
                "outputs": [u, v],
                "signs": signs((u, v)),
            }
            if delete:
                sample["after_deleting_first"] = [a[3], b[3]]
            else:
                sample["next_observation"] = OBS[pos]
            if u * v < 0:
                return sample
            if fallback is None:
                fallback = sample
    if fallback is None:
        raise ArithmeticError("no sign witness")
    return fallback


def classes(keys):
    counts = Counter(keys)
    return {
        "states": len(counts),
        "bits_fixed_width": (len(counts) - 1).bit_length(),
        "multiplicity": dict(sorted(Counter(counts.values()).items())),
    }


def study():
    histories = tuple(product(OBS, repeat=2))
    rows = [tables(h) for h in histories]
    signatures = {
        "mean": classes(state[0] for state, _, _, _ in rows),
        "covariance": classes(state[1] for state, _, _, _ in rows),
        "posterior": classes(state for state, _, _, _ in rows),
        "now": classes(now for _, now, _, _ in rows),
        "next": classes(future for _, _, future, _ in rows),
        "now_and_next": classes((now, future) for _, now, future, _ in rows),
        "sign_now": classes(signs(now) for _, now, _, _ in rows),
        "sign_now_and_next": classes(
            (signs(now), signs(future)) for _, now, future, _ in rows
        ),
        "posterior_and_delete_prediction": classes(
            (state, remaining[0]) for state, _, _, remaining in rows
        ),
        "posterior_and_delete_posterior": classes(
            (state, remaining) for state, _, _, remaining in rows
        ),
    }
    if (
        signatures["now"] != signatures["mean"]
        or signatures["now_and_next"] != signatures["posterior"]
    ):
        raise ArithmeticError("response partitions")
    return {
        "history_count": len(rows),
        "initial_queries": len(rows) * len(QUERIES),
        "one_step_queries": len(rows) * len(OBS) * len(QUERIES),
        "remove_reapply_checks": len(rows),
        "classes": signatures,
        "same_mean": witness(histories, rows, False),
        "same_posterior": witness(histories, rows, True),
        "scope": "Static classes after two observations. Bits only describe fixed-width finite-table labels. Zero counts as positive. Index-only deletion differs from supplying the removed observation.",
        "real_argument": "With real-valued predictions and spanning queries recover mu via x=0. Differences between y=1 and y=0 give K(x). For any v, K(tv)/t tends to P v. Thus mu and P are necessary and sufficient up to a change of representation.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )
