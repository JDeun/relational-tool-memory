"""R8822. Replay measured groups, common-cost crossovers and paired intervals."""

from fractions import Fraction
from math import fsum

import numpy as np
import rtm_repair_memodayoverhead_data as data
import rtm_repair_memodaypush_data as room
import rtm_repair_memodayserve_data as locker

eq = np.testing.assert_array_equal
_DIRECT = (0, 2)


def observations():
    """Recount each contiguous template from the timed, not diagnostic, answers."""
    hits = np.empty((5, 2, 2, 8), dtype=np.int64)
    wall = np.empty_like(hits, dtype=np.float64)
    energy = np.full_like(wall, -1.0)
    for study, start, first, pair, others in (
        (locker, 8765, 0, 4, (0, 2)),
        (room, 8815, 2, 3, (0, 1, 2)),
    ):
        target = study.read(start + 3)["target"]
        eq(target.shape, (64, 4))
        for model in range(2):
            raw = study.read(start + model)
            if study is locker:
                pred, ms, mj = (raw[k][1] for k in ("pred", "wallMs", "mJ"))
            else:
                pred, ms, mj = (raw[k] for k in ("timedPred", "wallMs", "mJ"))
            for comparison, other in enumerate(others, first):
                for side, arm in enumerate((pair, other)):
                    for block in range(8):
                        key = comparison, model, side, block
                        span = slice(8 * block, 8 * (block + 1))
                        times = ms[arm, span]
                        if not np.isfinite(times).all() or np.any(times <= 0):
                            raise ValueError("Invalid wall time")
                        wall[key] = fsum(times)
                        hits[key] = np.count_nonzero(pred[arm, span] == target[span])
                        a, b = mj[arm, block].tolist()
                        if arm == 0:
                            eq([a, b], [-1, -1])
                        elif np.isfinite([a, b]).all() and 0 <= a < b:
                            energy[key] = (b - a) / 1000
                        else:
                            raise ValueError("Missing GPU energy interval")
    return hits, wall, energy


def crossing(hits, wall):
    """Solve from the exact binary fractions of the measured milliseconds."""
    hp, hs = (int(sum(row)) for row in hits)
    tp, ts = (sum(map(Fraction.from_float, row.tolist())) for row in wall)
    intercept = hp * ts - hs * tp
    slope = 64 * (hp - hs)
    root = -intercept / slope if slope else -1
    return {
        "intercept": float(intercept),
        "slope": slope,
        "crossing": float(root) if root > 0 else -1.0,
        "neverWins": intercept <= 0 and slope <= 0,
    }


def _linear_interval(samples):
    """Interpolate ordered sample ranks at exactly 1/40 and 39/40."""
    ordered = np.sort(samples, axis=0)
    bounds = []
    for numerator in (1, 39):
        i, rem = divmod((len(samples) - 1) * numerator, 40)
        bounds.append(ordered[i] + (ordered[i + 1] - ordered[i]) * (rem / 40))
    return np.stack(bounds, axis=-1)


def estimates(hits, wall, energy, direct, counts):
    """Row zero uses every template once. Each remaining row is a paired draw."""
    hp, hs = hits @ counts.T
    tp, ts = wall @ counts.T
    if (hp <= 0).any() or (hs <= 0).any():
        raise ValueError("A resample has no correct answers")
    if (tp <= 0).any() or (ts <= 0).any():
        raise ValueError("A resample has nonpositive elapsed time")
    result = [tp / ts, hp - hs]
    for cost in (0, 25, 100, 500):
        p, s = tp + 64 * cost, ts + 64 * cost
        result.append(1000 * (hp * s - hs * p) / (p * s))
    if direct:
        result.append(np.zeros_like(tp))
    else:
        if not np.isfinite(energy).all() or (energy <= 0).any():
            raise ValueError("Missing GPU energy")
        ep, es = energy @ counts.T
        result.append(ep / hp - es / hs)
    rows = np.column_stack(result)
    return rows[0], _linear_interval(rows[1:])


def check(panel, score):
    eq(panel["overhead"], [0, 25, 100, 500])
    draws = np.random.default_rng(882001).integers(8, size=(4096, 8))
    eq(panel["draws"], draws)
    counts = np.ones((4097, 8), dtype=np.int64)
    counts[1:] = np.eye(8, dtype=np.int64)[draws].sum(axis=1)
    hits, wall, energy = observations()
    eq(panel["hits"], hits)
    for name, values in (("wall", wall), ("energy", energy)):
        np.testing.assert_allclose(
            panel[name], values, rtol=1e-13, atol=0, err_msg=name
        )
    expected = np.empty((5, 2), dtype=bool)
    for k, m in np.ndindex(5, 2):
        direct = k in _DIRECT
        h, t, e = hits[k, m], wall[k, m], energy[k, m]
        test = crossing(h, t)
        for field in ("intercept", "crossing"):
            # Avoid an absolute tolerance that could hide a tiny direct time.
            np.testing.assert_allclose(
                score[field][k, m], test[field], rtol=1e-11, atol=0, err_msg=field
            )
        for field in ("slope", "neverWins"):
            eq(score[field][k, m], test[field], err_msg=field)
        point, interval = estimates(h, t, e, direct, counts)
        for field, value in (("estimate", point), ("ci", interval)):
            np.testing.assert_allclose(
                score[field][k, m], value, rtol=1e-11, atol=1e-11, err_msg=field
            )
        expected[k, m] = (
            test["neverWins"]
            if direct
            else h[0].sum() > h[1].sum()
            and fsum(t[0]) > fsum(t[1])
            and interval[5, 0] > 0
        )
    eq(score["expected"], expected)
    return expected


def report():
    expected = check(data.read(8820), data.read(8821))
    return {
        "run": 8822,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (8765, 8766, 8768, 8815, 8816, 8818, 8820, 8821)
        ],
        "layout": "Template counts, exact crossover signs, weighted paired resamples and linear percentile interpolation independently reproduced.",
    }, {"reproduced": np.ones((5, 2), dtype=bool), "expected": expected}


if __name__ == "__main__":
    data.io.save(data.file(8822, "verify"), *report())
