"""R9691. Compare memoization, full table construction and fresh application."""

import numpy as np
import rtm_repair_memodaylazy_data as m


def measure(raw, plan, ref, signs):
    for k, v in plan.items():
        np.testing.assert_array_equal(raw[k], v, strict=True)
    obs = raw["scores"]
    ns = raw["ns"]
    build = raw["build"]
    if (
        obs.shape != (5, 4, 32, 9, 16)
        or not np.isfinite(obs).all()
        or ns.shape != (5, 4, 32, 9, 3)
        or build.shape != (5, 16, 3, 3)
        or min(ns.min(), build.min()) <= 0
    ):
        raise ValueError("Incomplete observations")
    np.testing.assert_array_equal(obs > 0, signs)
    ctx = (np.arange(32) % 16)[None, :, None]
    index = plan["steps"][..., None]
    expected = ref.reshape(3, 27, 16, 16)[np.arange(9) % 3, index, ctx]
    error = np.abs(obs.astype(float) - expected).max()
    flips = np.count_nonzero(signs != (expected > 0))
    restored = np.array_equal(obs[:, :2], obs[:, 2:])
    count = len({(int(s % 16), int(plan["steps"][p, s])) for p, s in np.ndindex(4, 32)})
    np.testing.assert_array_equal(raw["entries"], np.full((5, 3), count))
    valid = bool(error <= 1e-4 and flips == 0 and restored)
    sums = ns[..., :2].sum((1, 2)).reshape(5, 3, 3, 2)
    sums[:, 1] += build[..., :2].sum(1)
    median = np.median(sums, axis=0).astype(np.int64)
    t = median[..., 0]
    peak = ns[..., 2].max((0, 1, 2)).reshape(3, 3)
    peak[1] = np.maximum(peak[1], build[..., 2].max((0, 1)))
    return {
        "ms": median / 1e6,
        "peak": peak,
        "retained": np.array([0, 16 * 27, count]) * 16 * 4,
        "valid": np.asarray(valid),
        "flips": np.asarray(flips),
        "error": np.asarray(error),
        "restored": np.asarray(restored),
        "saves": valid & (10 * t[2] <= 9 * t[:2].min(0)),
        "wins": valid & (10 * t[:, 0] <= 9 * t[:, 1:].min(1)),
    }


def report():
    ref = m.prev.read(9662)["scores"][0, :, :3]
    plan = m.read(9687)
    lock = m.read(9690)["scores"]
    rows = [measure(m.read(9688 + i), plan, ref[i], lock[i]) for i in range(2)]
    return m.meta(
        9691,
        [9662, 9687, 9688, 9689, 9690],
        "Per model and strategy (fresh, full, lazy) by path, wall and CPU ms for all 128 requests with build included. Retained bytes per path exclude Python bookkeeping.",
        arms=m.TIMED,
    ), {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    m.io.save(m.file(9691, "score"), *report())
