"""R9692. Replay the lazy cache, independently charging each full build."""

import numpy as np
import rtm_repair_memodaylazy_data as m

same = np.testing.assert_array_equal


def schedule(indices):
    if indices.shape != (6, 512, 3, 2, 4, 32) or indices.dtype != np.uint8:
        raise ValueError("Expected frozen history indices")
    pair = indices[0, 0, 1]
    steps = np.concatenate((pair[0, :, :16], pair[1, :, 16:]), axis=1)
    if steps.max() >= 27:
        raise ValueError("Unknown bank or strength")
    same(steps[:2], steps[2:])
    plan = {"steps": steps}
    rng = np.random.default_rng(968701)
    for key, shape in (("buildOrder", (5, 16, 3)), ("order", (5, 4, 32, 9))):
        arr = np.empty(shape, np.uint8)
        for row in arr.reshape(-1, shape[-1]):
            row[:] = rng.permutation(len(row))
        plan[key] = arr
    return plan


def costs(build, ns):
    for raw, shape in ((build, (5, 16, 3, 3)), (ns, (5, 4, 32, 9, 3))):
        if raw.shape != shape or raw.dtype != np.int64 or (raw[..., :2] <= 0).any():
            raise ValueError("Invalid timing series")
    totals = np.empty((5, 3, 3, 2), np.int64)
    for r, strategy, arm, clock in np.ndindex(totals.shape):
        elapsed = sum(map(int, ns[r, :, :, strategy * 3 + arm, clock].flat))
        if strategy == 1:
            elapsed += sum(map(int, build[r, :, arm, clock]))
        totals[r, strategy, arm, clock] = elapsed
    median = np.sort(totals, axis=0)[2]
    wall = median[..., 0]
    saves = 10 * wall[2] <= 9 * np.minimum(wall[0], wall[1])
    wins = 10 * wall[:, 0] <= 9 * np.minimum(wall[:, 1], wall[:, 2])
    return median / 1_000_000, saves, wins


def audit(raw, plan, grid, lock):
    for key in ("steps", "buildOrder", "order"):
        same(raw[key], plan[key], strict=True)
    values = raw["scores"]
    for arr, shape in ((values, (5, 4, 32, 9, 16)), (grid, (3, 3, 9, 16, 16))):
        if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError("Invalid prediction grid")
    same(lock, values > 0, strict=True)
    expected = np.empty_like(values[0])
    seen = {}
    for phase, site in np.ndindex(4, 32):
        ctx = site % 16
        row = int(plan["steps"][phase, site])
        bank, level = divmod(row, 9)
        expected[phase, site] = np.tile(grid[:, bank, level, ctx], (3, 1))
        copied = values[:, phase, site, 6:]
        first = seen.setdefault((ctx, row), copied)
        same(copied, first, strict=True)
    same(raw["entries"], np.full((5, 3), len(seen)))
    restored = np.array_equal(values[:, :2], values[:, 2:])
    valid = (
        restored
        and not (lock != (expected > 0)).any()
        and np.abs(values.astype(float) - expected).max() <= 1e-4
    )
    ms, saves, wins = costs(raw["build"], raw["ns"])
    return {
        "ms": ms,
        "valid": np.asarray(valid),
        "saves": saves & valid,
        "wins": wins & valid,
    }


def report():
    plan = schedule(m.prev.read(9659)["indices"])
    grid = m.prev.read(9662)["scores"]
    recorded, signs, results = (m.read(n) for n in (9687, 9690, 9691))
    for key, values in plan.items():
        same(recorded[key], values, strict=True)
    checks = [
        audit(m.read(9688 + i), plan, grid[0, i, :3], signs["scores"][i])
        for i in range(2)
    ]
    replay = {k: np.stack([row[k] for row in checks]) for k in checks[0]}
    for key, values in replay.items():
        same(results[key], values, strict=True)
    return m.meta(
        9692,
        [9659, 9662, *range(9687, 9692)],
        "Independent schedule, unique cache keys, repeat copies, sealed score signs, restoration, five timed totals and integer cost gates.",
    ), {
        "reproduced": np.asarray(True),
        **{k: replay[k] for k in ("valid", "saves", "wins")},
    }


if __name__ == "__main__":
    m.io.save(m.file(9692, "verify"), *report())
