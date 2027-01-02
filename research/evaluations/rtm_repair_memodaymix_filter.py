"""Track a shared tool from the matches that were actually observed."""

import numpy as np
from rtm_repair_memodayflow_bayes import estimate
from rtm_repair_memodaythird_plan import joint

TRAIN = (1 / 32, 0.1, 0.9)
HELD = (0.04, 0.02, 0.98)


def update(p, same, base, source, second):
    """A feedback likelihood reverses when the other tool is selected."""
    hazard, lo, hi = source
    low = np.where(second, hi, lo)
    high = np.where(second, lo, hi)
    q = (1 - p) * low + p * high

    def evidence(rate):
        return np.where(same, rate + (1 - rate) * base, (1 - rate) * (1 - base))

    upper = p * evidence(high)
    norm = upper + (1 - p) * evidence(low)
    if (norm <= 0).any():
        raise ValueError("Impossible observation")
    return q, hazard + (1 - 2 * hazard) * upper / norm


def track(m, match, selected, length, source, *, route=None):
    """Return the pre-read replay risk and posterior weight of a fresh reply.

    The order filter is exogenous: the tool's earlier replies are not fed back
    into order states, and the tool sees only earlier match indicators.
    """
    m, match, selected = map(np.asarray, (m, match, selected))
    n = len(m)
    if (
        length < 1
        or not n
        or n % (4 * length)
        or m.shape != (n,)
        or selected.shape != (n,)
        or selected.dtype.kind != "b"
        or match.shape != (n,)
        or match.dtype.kind != "b"
        or not ((m >= -1e-12) & (m <= 1 + 1e-12)).all()
    ):
        raise ValueError("Invalid tool panel")
    mask = selected.reshape(-1, 4, length)
    if not (mask.sum(axis=1) == 1).all():
        raise ValueError("One selected observation per shared tool and time required")
    hazard, lo, hi = source
    if not 0 <= hazard <= 1 or not 0 < lo < hi < 1:
        raise ValueError("Invalid source dynamics")
    if route is None:
        route = np.where(selected, 0, -1)
    if (
        route.shape != (n,)
        or route.dtype.kind != "i"
        or (route[~selected] != -1).any()
        or not np.isin(route[selected], [0, 1]).all()
    ):
        raise ValueError("Unexpected tool assignment")
    m = np.clip(m, 0, 1)
    rows = np.arange(n).reshape(mask.shape)
    active = (rows * mask).sum(axis=1)
    risk = np.zeros(n)
    weight = np.zeros(n)
    fixed = np.zeros(n)
    p = np.full(len(mask), 0.5)
    for row in active.T:
        same = match[row]
        base = m[row]
        q, p = update(p, same, base, source, route[row] == 1)
        risk[row] = q
        weight[row] = np.where(same, (1 - q) * base / (q + (1 - q) * base), 1.0)
        fixed[row] = np.where(same, base / (1 + base), 1.0)

    return risk, weight, fixed


def forecast(panel, sku, extra, length, order=TRAIN, source=TRAIN, *, route=None):
    """Forecast targets by marginalising the two possible receipt sources."""
    n = len(panel["h"])
    sku, extra = map(np.asarray, (sku, extra))
    if (
        sku.shape != (n,)
        or sku.dtype.kind not in "iu"
        or (sku > 3).any()
        or (sku < 0).any()
        or (panel["probes"] == sku[:, None]).any()
        or extra.shape != (1, n)
        or extra.dtype.kind != "i"
        or (extra < -1).any()
        or (extra > 3).any()
    ):
        raise ValueError("Invalid diagnostic SKU or third receipt")
    rows = np.arange(n)
    two = estimate(panel, length, *order)
    base = two["filter"]
    mass = joint(panel, two["prior"], *order[1:])[rows, sku]
    np.testing.assert_allclose(mass.sum(axis=1), base, rtol=0, atol=1e-12)
    old = panel["h"][rows, sku]
    m = mass[rows, old].sum(axis=1)
    observed = extra[0]
    seen = observed >= 0
    same = observed == old
    risk, weight, fixed = track(m, same, seen, length, source, route=route)
    # A fresh response uses its joint mass, a replay is independent of the
    # current target conditional on the archive, so its day law remains base.
    picked = rows[seen]
    evidence = mass[picked, observed[seen]]

    def condition(rate):
        out = base.copy()
        copy = rate[:, None]
        z = (1 - copy) * evidence + copy * same[picked, None] * base[picked]
        total = z.sum(axis=1, keepdims=True)
        if (total <= 0).any():
            raise ValueError("Zero target mass")
        out[picked] = z / total
        return out

    return (
        two,
        np.stack((base, condition(risk[picked]), condition(np.full(len(picked), 0.5)))),
        weight,
        fixed,
    )
