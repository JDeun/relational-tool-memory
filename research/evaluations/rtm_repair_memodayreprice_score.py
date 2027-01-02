"""R9677. Include all table construction in the repeated-read comparison."""

import numpy as np
import rtm_repair_memodayreprice_data as m

eq = np.testing.assert_array_equal


def compare(raw, plan, ref, seal):
    for k, v in plan.items():
        eq(raw[k], v, strict=True)
    if ref.shape != (3, 3, 9, 16, 16) or not np.isfinite(ref).all():
        raise ValueError("Invalid sealed baseline")
    for k, shape in (("scores", (5, 4, 32, 6, 16)), ("table", (5, 16, 3, 27, 16))):
        if (
            raw[k].shape != shape
            or raw[k].dtype != np.float32
            or not np.isfinite(raw[k]).all()
        ):
            raise ValueError("Invalid response grid")
        eq(seal[k], raw[k] > 0)
    grid = ref.reshape(3, 27, 16, 16).transpose(2, 0, 1, 3)
    q = grid[
        (np.arange(32) % 16)[None, :, None], np.arange(3), plan["steps"][..., None]
    ]
    expected = np.concatenate((q, q), axis=2)
    table_errors = np.abs(raw["table"].astype(float) - grid).max((0, 1, 3, 4))
    score_errors = np.abs(raw["scores"].astype(float) - expected).max((0, 1, 2, 4))
    changes = np.sum(seal["scores"] != (expected > 0), axis=(0, 1, 2, 4))
    table_changes = np.sum(seal["table"] != (grid > 0), axis=(0, 1, 3, 4))
    restored = np.array_equal(raw["scores"][:, :2], raw["scores"][:, 2:])
    valid = (
        restored
        and not changes.any()
        and not table_changes.any()
        and max(score_errors.max(), table_errors.max()) <= 1e-4
    )
    for name, shape in (("build", (5, 16, 3, 3)), ("ns", (5, 4, 32, 6, 3))):
        if (
            raw[name].shape != shape
            or raw[name].dtype != np.int64
            or raw[name].min() <= 0
        ):
            raise ValueError("Invalid measurement")
    eq(raw["retained"], np.full(5, 3 * 16 * 27 * 16 * 4))
    cost = raw["ns"]
    build = raw["build"]
    base = build[..., :2].sum(1)
    sums = cost[..., :2].sum((1, 2))
    direct = sums[:, :3]
    lookup = sums[:, 3:]
    total = np.stack([direct, base, lookup, base + lookup], axis=1)
    times = np.median(total, axis=0) / 1e6
    peaks = np.stack(
        [
            cost.max((0, 1, 2))[:3, 2],
            build.max((0, 1))[:, 2],
            cost.max((0, 1, 2))[3:, 2],
        ]
    )
    saved = (times[3, :, 0] <= 0.9 * times[0, :, 0]) & valid
    wins = (
        np.array([np.all(times[i, 0, 0] <= 0.9 * times[i, 1:, 0]) for i in (0, 3)])
        & valid
    )
    return {
        "ms": times,
        "peak": peaks,
        "scoreErrors": score_errors,
        "tableErrors": table_errors,
        "flips": changes,
        "tableFlips": table_changes,
        "restored": np.asarray(restored),
        "valid": np.asarray(valid),
        "saves": saved,
        "wins": wins,
        "retained": raw["retained"][0] // 3,
        "inputBytes": raw["inputBytes"],
    }


def report():
    grid = m.prev.read(9662)["scores"][0, :, :3]
    plan, lock = m.read(9673), m.read(9676)
    rows = [
        compare(m.read(9674 + i), plan, grid[i], {k: v[i] for k, v in lock.items()})
        for i in range(2)
    ]
    return m.meta(
        9677,
        [9662, 9673, 9674, 9675, 9676],
        "Model, on demand / table construction / copy / construction plus copy, path, wall and CPU milliseconds. Median of five totals. Peak incremental allocated bytes exclude resident inputs and tables. Storage per path.",
        arms=m.TIMED,
    ), {k: np.stack([row[k] for row in rows]) for k in rows[0]}


if __name__ == "__main__":
    m.io.save(m.file(9677, "score"), *report())
