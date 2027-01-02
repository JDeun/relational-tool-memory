"""Independent reconstruction of a budgeted third delivery query."""

from operator import index

import numpy as np
from rtm_repair_memodayflow_check import _filter


def _public(panel):
    n = len(panel["h"])
    public = {}
    for key, shape, lo, hi in (
        ("a", (n, 4, 8), 0, 3),
        ("h", (n, 8), 0, 3),
        ("probes", (n, 2), 0, 3),
        ("receipts", (n, 2), 0, 3),
        ("item", (n,), 4, 7),
    ):
        x = np.asarray(panel[key])
        if (
            not n
            or x.shape != shape
            or x.dtype.kind not in "iu"
            or not ((lo <= x) & (x <= hi)).all()
        ):
            raise ValueError(f"Invalid {key} table")
        public[key] = x.astype(np.int64, copy=False)
    if (public["probes"][:, 0] == public["probes"][:, 1]).any():
        raise ValueError("Expected two distinct prior diagnostics")
    return public


def joint(panel, prior, low, high):
    """Conditional mass over response and target day, for each candidate SKU."""
    p = _public(panel)
    a, h, probes, receipts = (p[k] for k in ("a", "h", "probes", "receipts"))
    prior = np.asarray(prior, dtype=np.float64)
    n = len(h)
    if prior.shape != (n,) or not ((0 <= prior) & (prior <= 1)).all():
        raise ValueError("Expected one valid pre-observation probability per order")
    if not (0 <= low <= 1 and 0 <= high <= 1):
        raise ValueError("Invalid retention probabilities")
    # The old and new suppliers are independent of the regime. Integrate
    # over that regime before conditioning both receipts on the same world.
    retain = low * (1 - prior) + high * prior
    rows = np.arange(n)
    sku = np.arange(4)
    mass = np.zeros((n, 4, 4, 4), dtype=np.float64)
    for old in range(4):
        usual = h == a[:, old]
        history = 9 ** usual.sum(1)
        for now in range(4):
            supplier = history * (3 if old == now else 1)
            days = a[:, now]
            for outcome, chance in (
                (days, 1 - retain),
                (np.where(usual, days, h), retain),
            ):
                agrees = (outcome[rows[:, None], probes] == receipts).all(1)
                weight = supplier * chance * agrees
                target = outcome[rows, p["item"]]
                mass[rows[:, None], sku, outcome[:, :4], target[:, None]] += weight[
                    :, None
                ]
    total = mass.sum(axis=(2, 3), keepdims=True)
    if (total <= 0).any():
        raise ValueError("Unreachable receipts under the proposed prior")
    return mass / total


def check(panel, planned, length=64):
    """Verify the plan without reading any third receipt or current target."""
    if isinstance(length, (bool, np.bool_)) or index(length) <= 0:
        raise ValueError("Invalid stream length")
    length = index(length)
    p = _public(panel)
    n = len(p["h"])
    if n % (4 * length):
        raise ValueError("Expected groups of four complete streams")
    previous = np.asarray(panel["previous"])
    if previous.shape != (n,) or previous.dtype.kind not in "iu":
        raise ValueError("Invalid delayed target table")
    start = np.arange(n) % length == 0
    if (previous[start] != -1).any() or not (
        (0 <= previous[~start]) & (previous[~start] < 4)
    ).all():
        raise ValueError("Only stream starts should omit a delayed target")
    p["previous"] = previous.astype(np.int64, copy=False)
    filtered = _filter(p, n // length, length, 1 / 32, 0.1, 0.9)
    mass = joint(p, filtered["prior"], 0.1, 0.9)
    forecast = filtered["filter"]
    np.testing.assert_allclose(
        mass.sum(2), np.broadcast_to(forecast[:, None], (n, 4, 4)), rtol=0, atol=1e-12
    )
    best = forecast.max(1)
    gain = np.maximum(0.0, np.round(mass.max(axis=3).sum(2) - best[:, None], 12))
    gain[np.arange(n)[:, None], p["probes"]] = -np.inf
    sku = gain.argmax(1).astype(np.int64)
    value = gain[np.arange(n), sku]
    uncertainty = np.round(1 - best, 12)

    # Each row contains four simultaneous orders in stream order.
    accounts = np.arange(n).reshape(-1, 4, length).transpose(0, 2, 1).reshape(-1, 4)
    selected = np.zeros((3, n), dtype=bool)
    for policy, scores in enumerate((value, uncertainty)):
        pick = scores[accounts].argmax(1)
        selected[policy, accounts[np.arange(len(accounts)), pick]] = True
    rotation = (accounts[:, 0] % length) % 4
    selected[2, accounts[np.arange(len(accounts)), rotation]] = True
    expected = {
        "sku": sku,
        "gain": value,
        "uncertainty": uncertainty,
        "selected": selected,
    }
    for key, ref in expected.items():
        got = np.asarray(planned[key])
        if got.dtype != ref.dtype or got.shape != ref.shape:
            raise AssertionError(f"Invalid {key} dtype or shape")
        if ref.dtype.kind == "f":
            # Compare adjacent rounded bins as integers. Floating subtraction of
            # adjacent 12-place decimals can produce just over 1e-12.
            # Every discrete selection and SKU still has to agree exactly.
            if (
                not np.isfinite(got).all()
                or np.any(np.abs(np.rint(got * 1e12) - np.rint(ref * 1e12)) > 1)
                or not np.array_equal(got, np.round(got, 12))
            ):
                raise AssertionError(f"Unexpected rounded {key}")
        else:
            np.testing.assert_array_equal(got, ref, err_msg=key)
    return mass
