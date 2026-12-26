"""R9678. Independent replay of fixed-prefix predictions and paid table costs."""

import numpy as np
import rtm_repair_memodayreprice_data as m


def same(a, b):
    np.testing.assert_array_equal(a, b, strict=True)


def schedule(indices, plan):
    if indices.shape != (6, 512, 3, 2, 4, 32) or indices.dtype != np.uint8:
        raise ValueError("Invalid history indices")
    pair = indices[0, 0, 1]
    steps = np.hstack((pair[0, :, :16], pair[1, :, 16:]))
    if steps.max() >= 27:
        raise ValueError("Invalid table index")
    same(steps[0], steps[2])
    same(steps[1], steps[3])
    same(plan["steps"], steps)
    rng = np.random.default_rng(967301)
    for key, shape in (("buildOrder", (5, 16, 3)), ("order", (5, 4, 32, 6))):
        expected = np.empty(shape, np.uint8)
        for row in expected.reshape(-1, shape[-1]):
            row[:] = rng.permutation(len(row))
        same(plan[key], expected)


def prices(build, reads):
    for raw, shape in ((build, (5, 16, 3, 3)), (reads, (5, 4, 32, 6, 3))):
        if raw.shape != shape or raw.dtype != np.int64 or np.any(raw <= 0):
            raise ValueError("Invalid timing or peak bytes")
    totals = np.zeros((5, 4, 3, 2), np.int64)
    peaks = np.zeros((3, 3), np.int64)
    for arm in range(3):
        series = (reads[..., arm, :], build[..., arm, :], reads[..., arm + 3, :])
        for j, raw in enumerate(series):
            peaks[j, arm] = raw[..., 2].max()
            for r in range(5):
                for clock in range(2):
                    totals[r, j, arm, clock] = sum(map(int, raw[r, ..., clock].flat))
    totals[:, 3] = totals[:, 1] + totals[:, 2]
    middle = np.sort(totals, axis=0)[2]
    wall = middle[..., 0]
    saves = 10 * wall[3] <= 9 * wall[0]
    wins = np.array([10 * wall[j, 0] <= 9 * min(wall[j, 1:]) for j in (0, 3)])
    return middle / 1_000_000, peaks, saves, wins


def audit(raw, plan, ref, lock, input_bytes):
    for key in ("steps", "buildOrder", "order"):
        same(raw[key], plan[key])
    scores, table = raw["scores"], raw["table"]
    for key, values, shape in (
        ("scores", scores, (5, 4, 32, 6, 16)),
        ("table", table, (5, 16, 3, 27, 16)),
        ("grid", ref, (3, 3, 9, 16, 16)),
    ):
        if (
            values.shape != shape
            or values.dtype != np.float32
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid response shape, dtype or value")
        if key != "grid":
            same(lock[key], values > 0)
    grid = np.stack([ref[:, b, k] for b, k in np.ndindex(3, 9)], axis=2).swapaxes(0, 1)
    selected = np.empty((4, 32, 6, 16), np.float32)
    for phase, site in np.ndindex(4, 32):
        row = plan["steps"][phase, site]
        ctx = site % 16
        selected[phase, site] = np.tile(grid[ctx, :, row], (2, 1))
        same(scores[:, phase, site, 3:], table[:, ctx, :, row])
    restored = all(np.array_equal(scores[:, i], scores[:, i + 2]) for i in range(2))
    result = {"restored": np.asarray(restored)}
    valid = restored
    for key, target, flip, err, axis in (
        ("scores", selected, "flips", "scoreErrors", 3),
        ("table", grid, "tableFlips", "tableErrors", 2),
    ):
        n = raw[key].shape[axis]
        diff = np.moveaxis(raw[key].astype(float) - target, axis, 0)
        mismatch = np.moveaxis(lock[key] != (target > 0), axis, 0)
        result[err] = np.max(np.abs(diff.reshape(n, -1)), axis=1)
        result[flip] = np.count_nonzero(mismatch.reshape(n, -1), axis=1)
        valid = valid and not mismatch.any() and result[err].max() <= 1e-4
    same(raw["retained"], np.full(5, table[0].nbytes, np.int64))
    same(raw["inputBytes"], np.asarray(input_bytes, np.int64))
    ms, peak, saves, wins = prices(raw["build"], raw["ns"])
    return dict(
        result,
        ms=ms,
        peak=peak,
        valid=np.asarray(valid),
        saves=saves & valid,
        wins=wins & valid,
        retained=np.asarray(table[0, :, 0].nbytes, np.int64),
        inputBytes=raw["inputBytes"],
    )


def report():
    indices = m.prev.read(9659)["indices"]
    baseline = m.prev.read(9662)
    same(baseline["indices"], indices)
    plan, lock, score = (m.read(n) for n in (9673, 9676, 9677))
    schedule(indices, plan)
    rows = []
    for i in range(2):
        states = m.prev.read(9660 + i)
        size = (
            states["x"][0].nbytes
            + states["z"][0].nbytes
            + (states["prob"][0] >= 0.5).nbytes
        )
        rows.append(
            audit(
                m.read(9674 + i),
                plan,
                baseline["scores"][0, i, :3],
                {k: v[i] for k, v in lock.items()},
                size,
            )
        )
    if rows[0].keys() != score.keys():
        raise ValueError("Unexpected score fields")
    replay = {k: np.stack([row[k] for row in rows]) for k in score}
    for k, v in replay.items():
        same(score[k], v)
    return m.meta(
        9678,
        [9659, 9660, 9661, 9662, *range(9673, 9678)],
        "Rebuilt the first partial history, seeded trial order, sealed signs, exact copies, restoration, bytes, and integer median cost gates for both models.",
    ), {"reproduced": np.asarray(True), **replay}


if __name__ == "__main__":
    m.io.save(m.file(9678, "verify"), *report())
