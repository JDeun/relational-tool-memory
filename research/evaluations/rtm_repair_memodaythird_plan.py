"""Allocate one extra diagnostic across four simultaneous delivery streams."""

import numpy as np
from rtm_repair_memodayflow_bayes import _codes, estimate


def joint(panel, prior, low, high):
    """Return P(receipt, target day | history, two receipts) for each probe SKU.

    The prior describes the retention regime before today's evidence. A single
    keep decision applies to all exceptions in an order, including the target.
    """
    n = len(panel["a"])
    a = _codes(panel, "a", (n, 4, 8), 0, 3)
    h = _codes(panel, "h", (n, 8), 0, 3)
    item = _codes(panel, "item", (n,), 4, 7)
    probes = _codes(panel, "probes", (n, 2), 0, 3)
    receipts = _codes(panel, "receipts", (n, 2), 0, 3)
    prior = np.asarray(prior, dtype=np.float64)
    rates = np.asarray((low, high), dtype=np.float64)
    if (
        prior.shape != (n,)
        or rates.shape != (2,)
        or any(not np.all((0 <= x) & (x <= 1)) for x in (prior, rates))
    ):
        raise ValueError("Invalid pre-receipt probabilities or retention rates")
    if (probes[:, 0] == probes[:, 1]).any():
        raise ValueError("Repeated diagnostic SKU")

    old, now, keep = np.indices((4, 4, 2)).reshape(3, -1)
    match = a == h[:, None]
    # Each match has nine times the likelihood of a specific mismatch.
    # Staying with one supplier is three times as likely as each alternative.
    weight = (9 ** match.sum(axis=2, dtype=np.int64))[:, old]
    weight *= np.where(old == now, 3, 1)
    days = np.where(keep[None, :, None] & ~match[:, old], h[:, None], a[:, now])
    rows = np.arange(n)[:, None]
    worlds = np.arange(len(keep))
    for k in range(2):
        weight *= days[rows, worlds, probes[:, k, None]] == receipts[:, k, None]
    target = days[rows, worlds, item[:, None]]
    mass = np.zeros((n, 2, 4, 4, 4), dtype=np.int64)
    for sku in range(4):
        np.add.at(mass, (rows, keep, sku, days[:, :, sku], target), weight)
    p = ((1 - prior) * rates[0] + prior * rates[1])[:, None, None, None]
    evidence = (1 - p) * mass[:, 0] + p * mass[:, 1]
    total = evidence.sum(axis=(-2, -1), keepdims=True)
    if (total <= 0).any():
        raise ValueError("Impossible diagnostic receipts under the supplied prior")
    return evidence / total


def plan(panel, length=64):
    """Choose the same candidate SKU for value, uncertainty and rotation."""
    forecast = estimate(panel, length, 1 / 32, 0.1, 0.9)
    n = len(forecast["prior"])
    if not n or n % (4 * length):
        raise ValueError("Expected blocks of four complete streams")
    mass = joint(panel, forecast["prior"], 0.1, 0.9)
    before = forecast["filter"].max(axis=1)
    # For every possible receipt choose its best target day, then sum the
    # joint masses. The still-unseen third receipt is integrated out here.
    gains = np.round(mass.max(axis=-1).sum(axis=-1) - before[:, None], 12)
    gains[np.arange(n)[:, None], panel["probes"]] = -np.inf
    sku = gains.argmax(axis=1).astype(np.int64)
    gain = gains[np.arange(n), sku]
    uncertainty = np.round(1 - before, 12)

    # Contiguous streams, with a separate allocation at every time offset.
    rows = np.arange(n).reshape(-1, 4, length)
    chosen = np.stack(
        (
            gain[rows].argmax(axis=1),
            uncertainty[rows].argmax(axis=1),
            np.broadcast_to(np.arange(length) % 4, (len(rows), length)),
        )
    )
    selected = chosen[:, :, None, :] == np.arange(4)[None, None, :, None]
    return {
        "sku": sku,
        "gain": gain,
        "uncertainty": uncertainty,
        "selected": selected.reshape(3, n),
    }
