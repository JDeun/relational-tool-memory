"""R8821. At what shared overhead does paying for a second cache pay off?"""

import numpy as np
import rtm_repair_memodayoverhead_data as data

DIRECT = np.array([True, False, True, False, False])[:, None]


def boundary(hits, wall):
    pair, other = np.moveaxis(hits, -1, 0)
    tp, ts = np.moveaxis(wall, -1, 0)
    intercept = pair * ts - other * tp
    slope = 64 * (pair - other)
    root = np.divide(
        -intercept,
        slope,
        where=slope != 0,
        out=np.full_like(intercept, -1.0, dtype=float),
    )
    return {
        "intercept": intercept,
        "slope": slope,
        "crossing": np.where(root > 0, root, -1.0),
        "neverWins": (intercept <= 0) & (slope <= 0),
    }


def summarize(hits, wall, energy, draws, overhead):
    if any(
        x.shape != (5, 2, 2, 8) or not np.isfinite(x).all()
        for x in (hits, wall, energy)
    ):
        raise ValueError("Invalid timing summary")
    if (
        (wall <= 0).any()
        or hits.dtype.kind not in "iu"
        or ((hits < 0) | (hits > 32)).any()
    ):
        raise ValueError("Invalid per-template hit count or time")
    if (
        draws.shape != (4096, 8)
        or draws.dtype.kind not in "iu"
        or draws.min() < 0
        or draws.max() > 7
    ):
        raise ValueError("Invalid template resampling schedule")
    np.testing.assert_array_equal(overhead, [0.0, 25.0, 100.0, 500.0])
    invalid = DIRECT[:, 0, None, None] & np.array([False, True])
    invalid = np.broadcast_to(invalid, (5, 2, 2))
    if (energy[invalid] != -1).any() or (energy[~invalid] <= 0).any():
        raise ValueError("Expected valid GPU counters, unavailable for direct")
    # Row zero uses every block once. Resample the same eight-policy blocks
    # for both methods within each pair, preserving the common cost per policy.
    sampled = np.vstack((np.arange(8), draws))
    h, t, e = [
        np.take(x, sampled, axis=-1).sum(-1)
        for x in (hits.astype(np.int64), wall, energy)
    ]
    if (h <= 0).any():
        raise ValueError("Undefined energy per correct answer")
    rates = 1000 * h[..., None] / (t[..., None] + 64 * overhead)
    ej = e / h
    metrics = np.concatenate(
        (
            (t[:, :, 0] / t[:, :, 1])[..., None],
            (h[:, :, 0] - h[:, :, 1])[..., None],
            rates[:, :, 0] - rates[:, :, 1],
            np.where(DIRECT[..., None], 0.0, ej[:, :, 0] - ej[:, :, 1])[..., None],
        ),
        axis=-1,
    )
    estimate = metrics[:, :, 0]
    ci = np.moveaxis(np.quantile(metrics[:, :, 1:], [0.025, 0.975], axis=2), 0, -1)
    line = boundary(h[..., 0], t[..., 0])
    expected = np.where(
        DIRECT,
        line["neverWins"],
        (estimate[..., 0] > 1) & (estimate[..., 1] > 0) & (ci[..., 5, 0] > 0),
    )
    return {**line, "estimate": estimate, "ci": ci, "expected": expected}


def report():
    return {
        "run": 8821,
        "registration": data.REG,
        "sources": [data.PINS[8820]],
        "layout": "Pair vs locker direct, locker copy, room direct, room copy, room push. Per comparison and model, Tp/Ts, Hp-Hs, P minus S correct/s at added 0/25/100/500 ms per policy, and GPU J/correct difference (direct omitted, placeholder zero). Linear percentile limits. Crossing is positive ms only, -1 otherwise. Expected on push is descriptive.",
    }, summarize(**data.read(8820))


if __name__ == "__main__":
    data.io.save(data.file(8821, "score"), *report())
