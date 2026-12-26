"""R8924. Independently certify strict payback in whole 256-request batches."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaypayoff_data as data
import rtm_repair_memodaythin_data as thin
from rtm_repair_memodayonestate_verify import _check

eq = np.testing.assert_array_equal


def crossing(base_hits, hits, base_cost, cost, setup):
    """Find the first strict saving by comparing exact full costs per hit."""
    if any(x is None or x <= 0 for x in (base_hits, hits, base_cost, cost, setup)):
        return 0
    reference = Fraction(int(base_cost), int(base_hits))
    if Fraction(int(cost), int(hits)) >= reference:
        return -1

    def cheaper(k):
        return Fraction(int(setup) + k * int(cost), k * int(hits)) < reference

    low, high = 0, 1
    while not cheaper(high):
        low, high = high, 2 * high
    while high - low > 1:
        mid = (low + high) // 2
        if cheaper(mid):
            high = mid
        else:
            low = mid
    return high


def _nanoseconds(values):
    """Round each individual elapsed interval back to the clock's unit."""
    ns = [round(float(x) * 1_000_000) for x in values.flat]
    if any(t <= 0 for t in ns):
        raise ValueError("Expected positive measured times")
    return sum(ns)


def _millijoules(counters):
    if counters.dtype.kind not in "iu":
        raise ValueError("Expected integer GPU counters")
    pairs = counters.reshape(-1, 2).tolist()
    if any(a < 0 or b <= a for a, b in pairs):
        return None
    return sum(b - a for a, b in pairs)


def audit(raw, hits):
    _check(hits, (7,), "hits", codes=257)
    wall, training = raw["wallMs"], np.asarray(raw["trainingMs"])
    energy, fit_energy = raw["mJ"], raw["trainingMJ"]
    peak, fit_peak = raw["peakExtra"], np.asarray(raw["trainingPeak"])
    for x, shape in (
        (wall, (7, 64, 4)),
        (training, ()),
        (energy, (7, 8, 2)),
        (fit_energy, (2,)),
        (peak, (7, 64, 4)),
        (fit_peak, ()),
    ):
        eq(x.shape, shape)
    for x in (wall, training):
        if x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError("Invalid measured times")
    for x in (peak, fit_peak):
        if x.dtype.kind not in "iu" or np.any(x < 0):
            raise ValueError("Invalid peak bytes")

    setup_ns = _nanoseconds(training)
    setup_mj = _millijoules(fit_energy)
    elapsed = [_nanoseconds(row) for row in wall]
    metered = [_millijoules(row) for row in energy]
    horizon = np.zeros((6, 2), dtype=np.int64)
    joint = np.zeros(6, dtype=np.int64)
    rates = np.empty((7, 2))
    per_hit = np.full((7, 2), -1.0)
    maximum = np.empty(7, dtype=np.int64)
    for arm, count in enumerate(hits.tolist()):
        init_time, init_energy = (setup_ns, setup_mj) if arm else (0, 0)
        maximum[arm] = max(int(peak[arm].max()), int(fit_peak) if arm else 0)
        for col, batches in enumerate((1, 4)):
            correct = batches * count
            time = batches * elapsed[arm] + init_time
            rates[arm, col] = float(Fraction(correct * 1_000_000_000, time))
            if correct and metered[arm] is not None and init_energy is not None:
                total = batches * metered[arm] + init_energy
                per_hit[arm, col] = float(Fraction(total, 1000 * correct))
        if arm == 0:
            continue
        a = crossing(hits[0], count, elapsed[0], elapsed[arm], init_time)
        b = crossing(hits[0], count, metered[0], metered[arm], init_energy)
        horizon[arm - 1] = (a, b)
        if a and b:
            joint[arm - 1] = -1 if min(a, b) < 0 else max(a, b)
    return {
        "crossing": horizon,
        "joint": joint,
        "goodput": rates,
        "perHit": per_hit,
        "peak": maximum,
        "passed": 0 < joint[2] <= 4 and hits[3] >= hits[0],
    }


def report():
    hits = thin.read(8918)["hits"]
    _check(hits, (2, 7), "hits", codes=257)
    rows = [audit(thin.read(8915 + i), hits[i]) for i in range(2)]
    checks = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    score = data.read(8923)
    for key, expected in checks.items():
        eq(score[key].shape, expected.shape, err_msg=key)
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], expected, atol=1e-12, rtol=1e-12, err_msg=key
            )
        else:
            eq(score[key], expected, err_msg=key)
    return {
        "run": 8924,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8915, 8916, 8918, 8923)],
        "layout": "Exact rational costs per hit and integer search for strict savings. Each trained path incurs its own single training charge.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{k: checks[k] for k in ("crossing", "joint", "passed")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8924, "verify"), *report())
