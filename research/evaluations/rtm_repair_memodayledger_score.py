"""R9511. One trusted direction after seven cache reads, with exact expectations."""

from fractions import Fraction as F
from math import comb

import numpy as np
import rtm_repair_memodayledger_data as m


def exact():
    """Condition on the conflict count, which has identical law in both regimes."""
    low, high = F(1, 32), F(12, 32)
    conflict = low * (1 - high) + high * (1 - low)
    agree_change = low * high / (1 - conflict)
    new_change = (low + high) / 2
    baseline = 32 * (1 - new_change)
    # An unchecked conflict has flip probabilities u and 1-u. A ledger bit
    # has rates a and b. Switching only on the favorable bit gives a gain
    # (1-2u)*abs(b-a)/2 per *other* conflict. Unseen sites and agreements
    # never cross 1/2. A verified site gains its own prior change probability.
    gap = 1 - 2 * low * (1 - high) / conflict
    result = [baseline] * 4
    for k in range(8):
        mass = comb(7, k) * conflict**k * (1 - conflict) ** (7 - k)
        new = new_change + k * gap * (high - low) / 2
        disputed = F(1, 2) + (k - 1) * gap**2 / 2 if k else new
        # The first address is a uniformly selected member of the seven.
        # If it agrees with history, its flip odds are regime-independent.
        first = (k * disputed + (7 - k) * agree_change) / 7
        for j, value in enumerate((disputed, first, new)):
            result[j] += mass * value
    return result


def paired(stale):
    avg = stale.mean(1)
    delta = avg[:, :1] - avg[:, 1:]
    n = len(avg)
    draw = np.random.default_rng(951101).integers(n, size=(4096, n))
    weights = np.stack([np.bincount(row, minlength=n) for row in draw])
    ci = np.quantile(weights @ delta / n, [0.025, 0.975], axis=0).T
    return avg.mean(0), delta.mean(0), ci


def gates(theory_gain, gain, ci, restored):
    cut = np.array([0.25, 0.25, 0.5])
    return restored and np.all((theory_gain >= cut) & (gain >= cut) & (ci[:, 0] > 0))


def evaluate(bank, raw):
    old = bank["old"]
    p = raw["prob"]
    shape = (len(old), 2, 4, 4)
    if (
        old.shape != (len(old), 32)
        or bank["truth"].shape != (len(old), 2, 32)
        or not all(np.isin(bank[k], (-1, 1)).all() for k in ("old", "truth"))
        or p.shape != (*shape, 32)
        or not ((0 <= p) & (p <= 1)).all()
        or raw["ns"].shape != (*shape, 2)
        or not (raw["ns"] > 0).all()
        or any(raw[k].shape != (*shape, 8) for k in ("site", "reply", "ledger"))
    ):
        raise ValueError("Invalid directions, probabilities or eight-read measurements")
    flip = (bank["truth"] != old[:, None])[:, :, None, None, :]
    hits = ((p > 0.5) == flip).sum(-1, dtype=np.int16)
    mean, gain, ci = paired(hits[:, :, 1])
    restored = all(
        np.array_equal(x[:, :, :2], x[:, :, 2:])
        for x in (raw["site"], raw["reply"], raw["ledger"], p, hits)
    )
    values = exact()
    theory_gain = np.asarray([float(values[0] - v) for v in values[1:]])
    wall, cpu = np.moveaxis(raw["ns"][:, :, 1], -1, 0) / 1e3
    axes = (0, 1)
    cost = np.stack(
        [
            wall.mean(axes),
            np.median(wall, axis=axes),
            np.percentile(wall, 95, axis=axes),
            cpu.mean(axes),
        ],
        axis=-1,
    )
    return {
        "exact": np.asarray(values, dtype=str),
        "theory": np.asarray(values, dtype=float),
        "theoryGain": theory_gain,
        "hits": hits,
        "mean": mean,
        "brier": ((p[:, :, 1] - flip[:, :, 0]) ** 2).mean((0, 1, 3)),
        "cost": cost,
        "gain": gain,
        "ci": ci,
        "restored": np.asarray(restored),
        "useful": np.asarray(gates(theory_gain, gain, ci, restored)),
    }


def report():
    return {
        "run": 9511,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9509, 9510)],
        "policies": m.ARMS,
        "seed": 951101,
        "layout": "Exact expected correct and observed counts over 32 targets. Hits by history, twin, phase, policy. Stale means, Brier, wall mean, median, p95 and CPU mean microseconds per eight reads. Gains compare conflict with first, new and cache. Paired 95% intervals resample histories after averaging twins.",
    }, evaluate(m.read(9509), m.read(9510))


if __name__ == "__main__":
    m.io.save(m.file(9511, "score"), *report())
