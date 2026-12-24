"""R9731. Reconstruct separate and packed signed readout timings independently."""

import numpy as np


def _replay(raw, indices, grid):
    if (
        indices.shape != (512, 3, 2, 4, 32)
        or indices.dtype != np.uint8
        or indices.max() > 8
    ):
        raise ValueError("Invalid evidence indices")
    first = indices[0, 1]
    steps = np.hstack((first[0, :, :16], first[1, :, 16:]))
    np.testing.assert_array_equal(steps[:2], steps[2:])
    np.testing.assert_array_equal(raw["steps"], steps, strict=True)
    rng = np.random.default_rng(972601)
    order = np.empty((5, 4, 32, 8), np.uint8)
    for i in np.ndindex(5, 4, 32):
        order[i] = rng.permutation(8)
    np.testing.assert_array_equal(raw["order"], order, strict=True)
    expected = np.empty((4, 32, 4, 16), np.float32)
    for phase, site in np.ndindex(4, 32):
        bank, source = divmod(int(steps[phase, site]), 3)
        expected[phase, site] = grid[:4, bank, source, site % 16]
    return expected


def audit(raw, indices, grid):
    """Compare eight measured paths against four preprojected score grids."""
    scores, ns = raw["scores"], raw["ns"]
    for data, shape in ((scores, (5, 4, 32, 8, 16)), (grid, (15, 3, 3, 16, 16))):
        if (
            data.shape != shape
            or data.dtype != np.float32
            or not np.isfinite(data).all()
        ):
            raise ValueError("Invalid scores or reference")
    if (
        ns.shape != (5, 4, 32, 8, 3)
        or ns.dtype != np.int64
        or ns[..., :2].min() < 1
        or ns[..., 2].min() < 0
    ):
        raise ValueError("Invalid time or allocation measurement")
    ref = _replay(raw, indices, grid)
    restored = all(np.array_equal(scores[:, p], scores[:, p + 2]) for p in (0, 1))
    wall, cpu, p95, peak, errors, flips = [], [], [], [], [], []
    for a in range(8):
        observed = scores[..., a, :]
        expected = ref[..., a % 4, :]
        errors.append(np.abs(observed.astype(float) - expected).max())
        flips.append(np.count_nonzero((observed > 0) != (expected > 0)))
        trials = ns[..., a, :]
        for col, totals in enumerate((wall, cpu)):
            sums = [sum(map(int, row[..., col].flat)) for row in trials]
            totals.append(sorted(sums)[2])
        peak.append(int(trials[..., 2].max()))
        # Linear quantile at (640 - 1) * 19/20. Interpolate in integer ns.
        times = sorted(map(int, trials[..., 0].flat))
        lo, rem = divmod((len(times) - 1) * 19, 20)
        p95.append(((20 - rem) * times[lo] + rem * times[lo + 1]) / 20_000_000)
    valid = restored and not any(flips) and max(errors) <= 1e-4

    def beats(a, b):
        return valid and 10 * wall[a] <= 9 * wall[b] and peak[a] <= peak[b]

    return {
        "wallMs": np.asarray(wall, dtype=float) / 1e6,
        "cpuMs": np.asarray(cpu, dtype=float) / 1e6,
        "p95Ms": np.asarray(p95),
        "peakBytes": np.asarray(peak, dtype=np.int64),
        "scoreError": np.asarray(errors),
        "flips": np.asarray(flips, dtype=np.int64),
        "restored": np.asarray(restored),
        "valid": np.asarray(valid),
        "saves": np.asarray([beats(i + 4, i) for i in range(4)]),
        "direct": np.asarray(beats(4, 6) and beats(4, 7)),
    }
