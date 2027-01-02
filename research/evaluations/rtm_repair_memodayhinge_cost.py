"""R9701. Timed internal merge versus pair, learned X and learned Z."""

import numpy as np
import rtm_repair_memodayhinge_data as m


def schedule(indices):
    if (
        indices.shape != (512, 3, 2, 4, 32)
        or indices.dtype != np.uint8
        or indices.max() > 8
    ):
        raise ValueError("Invalid bank and source indices")
    sites = np.arange(32)
    steps = indices[0, 1, sites // 16, :, sites].T.copy()
    if not np.array_equal(steps[:2], steps[2:]):
        raise ValueError("Schedule did not restore the bank and source")
    rng = np.random.default_rng(970101)
    order = np.stack([rng.permutation(7) for _ in range(5 * 4 * 32)])
    return {"steps": steps, "order": order.reshape(5, 4, 32, 7).astype(np.uint8)}


def compare(raw, plan, grid, hooks, retained, internal):
    for k in ("steps", "order"):
        np.testing.assert_array_equal(raw[k], plan[k], strict=True)
    scores, ns = raw["scores"], raw["ns"]
    if (
        scores.shape != (5, 4, 32, 7, 16)
        or scores.dtype != np.float32
        or grid.shape != (15, 3, 3, 16, 16)
        or grid.dtype != np.float32
        or not np.isfinite(scores).all()
        or not np.isfinite(grid).all()
        or ns.shape != (5, 4, 32, 7, 3)
        or ns.dtype != np.int64
        or (ns[..., :2] <= 0).any()
        or (ns[..., 2] < 0).any()
    ):
        raise ValueError("Invalid hinge timings or predictions")
    bank, source = np.divmod(plan["steps"][..., None], 3)
    ref = grid[np.arange(7), bank, source, (np.arange(32) % 16)[:, None]]
    error = np.abs(scores.astype(float) - ref).max((0, 1, 2, 4))
    flips = ((scores > 0) != (ref > 0)).sum((0, 1, 2, 4))
    restored = np.array_equal(scores[:, :2], scores[:, 2:])
    valid = bool(hooks and restored and error.max() <= 1e-4 and not flips.any())
    middle = np.sort(ns[..., :2].sum((1, 2)), axis=0)[2]
    peak = ns[..., 2].max((0, 1, 2))
    faster = np.array(
        [10 * int(middle[0, 0]) <= 9 * int(middle[j, 0]) for j in (1, 2, 3)]
    )
    no_larger = peak[0] <= peak[1:4]
    speed = faster & no_larger
    return {
        "wallMs": middle[:, 0] / 1e6,
        "cpuMs": middle[:, 1] / 1e6,
        "p95Ms": np.quantile(ns[..., 0], 0.95, axis=(0, 1, 2)) / 1e6,
        "peakBytes": peak,
        "scoreError": error,
        "flips": flips,
        "faster": faster,
        "noLarger": no_larger,
        "speed": speed,
        "restored": np.asarray(restored),
        "valid": np.asarray(valid),
        "saves": np.asarray(valid and retained and speed[0]),
        "wins": np.asarray(valid and internal and speed[1:].all()),
    }


def report():
    recorded, policy, checks = (m.read(n) for n in (9695, 9698, 9700))
    plan = schedule(recorded["indices"])
    for k, v in plan.items():
        np.testing.assert_array_equal(recorded[k], v, strict=True)
    flags = [checks[k] for k in ("hooks", "retained", "internal")]
    grid = policy["scores"]
    if grid.shape != (2, 15, 3, 3, 16, 16) or any(
        x.shape != (2,) or x.dtype != np.bool_ for x in flags
    ):
        raise ValueError("Expected both models and verified boolean decisions")
    rows = [
        compare(m.read(9696 + i), plan, grid[i], *(v[i] for v in flags))
        for i in range(2)
    ]
    return m.meta(
        9701,
        [9695, 9696, 9697, 9698, 9700],
        "Model by merged, pair, X, Z, plainX, plainZ, post. Median of five wall and CPU totals, linear p95 over 640 wall batches, maximum added bytes. Raw comparisons against pair, X, Z require at least 10% lower wall time and no higher peak. Saves requires retention against pair and wins requires internal superiority against both learned baselines. Both require valid measurements and hooks.",
    ), {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    m.io.save(m.file(9701, "cost"), *report())
