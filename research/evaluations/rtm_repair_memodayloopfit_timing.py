"""Independent CPU verification of the refinement timing and cost per hit."""

import numpy as np
from rtm_repair_memodayloopfit_data import TIMED_IDS


def _replay(raw, indices, grid, truth, labels):
    if (
        indices.shape != (512, 3, 2, 4, 32)
        or indices.dtype != np.uint8
        or indices.max() > 8
        or truth.shape != (512, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Invalid routing or reference labels")
    first = indices[0, 1]
    steps = np.hstack((first[0, :, :16], first[1, :, 16:]))
    np.testing.assert_array_equal(steps[:2], steps[2:])
    np.testing.assert_array_equal(raw["steps"], steps, strict=True)
    rng = np.random.default_rng(974701)
    order = np.empty((5, 4, 32, 10), np.uint8)
    for i in np.ndindex(5, 4, 32):
        order[i] = rng.permutation(10)
    np.testing.assert_array_equal(raw["order"], order, strict=True)
    expected = np.empty((4, 32, 10, 16), np.float32)
    hits = np.zeros(10, np.int64)
    for site in range(32):
        side = int(truth[0, site // 16, site] < 0)
        target = labels[site % 16, :, side]
        for phase in range(4):
            b, s = divmod(int(steps[phase, site]), 3)
            scores = grid[TIMED_IDS, b, s, site % 16]
            expected[phase, site] = scores
            hits += ((scores > 0) == target).sum(-1)
    if not hits.all():
        raise ValueError("Cannot compute wall time per hit for a zero-hit route")
    return expected, hits


def audit(raw, indices, grid, truth, labels, hooks, internal):
    """Replay each route from the grid once and verify all five timing repeats."""
    scores, ns = raw["scores"], raw["ns"]
    for data, shape in ((scores, (5, 4, 32, 10, 16)), (grid, (18, 3, 3, 16, 16))):
        if (
            data.shape != shape
            or data.dtype != np.float32
            or not np.isfinite(data).all()
        ):
            raise ValueError("Invalid scores or grid")
    if (
        ns.shape != (5, 4, 32, 10, 3)
        or ns.dtype != np.int64
        or ns[..., :2].min() < 1
        or ns[..., 2].min() < 0
    ):
        raise ValueError("Invalid timing or allocation")
    expected, hits = _replay(raw, indices, grid, truth, labels)
    restored = all(np.array_equal(scores[:, p], scores[:, p + 2]) for p in (0, 1))
    wall, cpu, p95, peak, errors, flips = [], [], [], [], [], []
    for a in range(10):
        observed = scores[..., a, :]
        ref = expected[..., a, :]
        errors.append(np.abs(observed.astype(float) - ref).max())
        flips.append(np.count_nonzero((observed > 0) != (ref > 0)))
        trials = ns[..., a, :]
        for col, totals in enumerate((wall, cpu)):
            sums = [sum(map(int, row[..., col].flat)) for row in trials]
            totals.append(sorted(sums)[2])
        peak.append(int(trials[..., 2].max()))
        # Exact linear interpolation at rank (640 - 1) * 19 / 20.
        times = sorted(map(int, trials[..., 0].flat))
        lo, rem = divmod((len(times) - 1) * 19, 20)
        p95.append(((20 - rem) * times[lo] + rem * times[lo + 1]) / 20_000_000)
    valid = bool(hooks and restored and not any(flips) and max(errors) <= 1e-4)
    # Compare ratios using integer cross products so exact 10% savings pass.
    wins = (
        valid
        and internal
        and all(
            10 * wall[0] * int(hits[j]) <= 9 * wall[j] * int(hits[0])
            and peak[0] <= peak[j]
            for j in (2, 3)
        )
    )
    wall_ms = np.asarray(wall, dtype=float) / 1e6
    return {
        "wallMs": wall_ms,
        "cpuMs": np.asarray(cpu, dtype=float) / 1e6,
        "p95Ms": np.asarray(p95),
        "peakBytes": np.asarray(peak, dtype=np.int64),
        "scoreError": np.asarray(errors),
        "flips": np.asarray(flips, dtype=np.int64),
        "restored": np.asarray(restored),
        "valid": np.asarray(valid),
        "hits": hits,
        "perHitMs": wall_ms / hits,
        "wins": np.asarray(wins, dtype=bool),
    }
