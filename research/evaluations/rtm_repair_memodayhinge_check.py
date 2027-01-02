"""R9702. Independent reconstruction of the hinge replay and efficiency decisions."""

import numpy as np
import rtm_repair_memodayhinge_data as m

same = np.testing.assert_array_equal


def reconstruct(recorded):
    ix = recorded["indices"]
    if ix.shape != (512, 3, 2, 4, 32) or ix.dtype != np.uint8 or (ix >= 9).any():
        raise ValueError("Invalid source history")
    first = ix[0, 1]
    steps = np.hstack((first[0, :, :16], first[1, :, 16:]))
    same(steps[0], steps[2])
    same(steps[1], steps[3])
    rng = np.random.default_rng(970101)
    order = np.empty((5, 4, 32, 7), np.uint8)
    for i in np.ndindex(5, 4, 32):
        order[i] = rng.permutation(7)
    same(recorded["steps"], steps, strict=True)
    same(recorded["order"], order, strict=True)
    return steps, order


def audit(raw, steps, order, grid, hooks, retained, internal):
    same(raw["steps"], steps, strict=True)
    same(raw["order"], order, strict=True)
    score = raw["scores"]
    ns = raw["ns"]
    for v, shape in ((grid, (15, 3, 3, 16, 16)), (score, (5, 4, 32, 7, 16))):
        if v.shape != shape or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError("Bad replay data")
    if (
        ns.shape != (5, 4, 32, 7, 3)
        or ns.dtype != np.int64
        or ns[..., :2].min() < 1
        or ns[..., 2].min() < 0
    ):
        raise ValueError("Bad measurements")
    expected = np.empty_like(score[0])
    for phase, site in np.ndindex(4, 32):
        b, s = divmod(int(steps[phase, site]), 3)
        expected[phase, site] = grid[:7, b, s, site % 16]
    restored = all(np.array_equal(score[:, j], score[:, j + 2]) for j in range(2))
    errors, flips, peak, p95, wall, cpu = [], [], [], [], [], []
    for arm in range(7):
        observed = score[..., arm, :]
        ref = expected[..., arm, :]
        errors.append(np.abs(observed.astype(float) - ref).max())
        flips.append(np.count_nonzero((observed > 0) ^ (ref > 0)))
        data = ns[..., arm, :]
        for column, out in enumerate((wall, cpu)):
            totals = [sum(map(int, row[..., column].flat)) for row in data]
            out.append(sorted(totals)[2])
        peak.append(int(data[..., 2].max()))
        # Linear interpolation at (640 - 1) * 19 / 20.
        batches = sorted(map(int, data[..., 0].flat))
        lo, rem = divmod((len(batches) - 1) * 19, 20)
        p95.append(((20 - rem) * batches[lo] + rem * batches[lo + 1]) / 20_000_000)
    faster = [wall[0] <= (9 * x) // 10 for x in wall[1:4]]
    memory = [peak[0] <= x for x in peak[1:4]]
    speed = [t and b for t, b in zip(faster, memory, strict=True)]
    valid = bool(hooks and restored and not sum(flips) and max(errors) <= 1e-4)
    return {
        "wallMs": np.array(wall) / 1e6,
        "cpuMs": np.array(cpu) / 1e6,
        "p95Ms": np.array(p95),
        "peakBytes": np.array(peak),
        "scoreError": np.array(errors),
        "flips": np.array(flips),
        "faster": np.array(faster),
        "noLarger": np.array(memory),
        "speed": np.array(speed),
        "restored": np.asarray(restored),
        "valid": np.asarray(valid),
        "saves": np.asarray(speed[0] and valid and retained),
        "wins": np.asarray(speed[1] and speed[2] and valid and internal),
    }


def report():
    steps, order = reconstruct(m.read(9695))
    grid = m.read(9698)["scores"]
    checks, measured = m.read(9700), m.read(9701)
    flags = [checks[k] for k in ("hooks", "retained", "internal")]
    if grid.shape != (2, 15, 3, 3, 16, 16) or any(
        x.shape != (2,) or x.dtype != np.bool_ for x in flags
    ):
        raise ValueError("Missing model or audit flag")
    rows = [
        audit(m.read(9696 + i), steps, order, grid[i], *(v[i] for v in flags))
        for i in range(2)
    ]
    if measured.keys() != rows[0].keys():
        raise ValueError("Unexpected timing result keys")
    replay = {k: np.stack([row[k] for row in rows]) for k in measured}
    for k, v in replay.items():
        if k == "p95Ms":
            np.testing.assert_allclose(
                measured[k], v, rtol=1e-12, atol=1e-12, strict=True
            )
        else:
            same(measured[k], v, strict=True)
    return m.meta(
        9702,
        [9695, 9696, 9697, 9698, 9700, 9701],
        "Independent site replay and score restoration, median trial sums, exact rational p95 interpolation and gated pair and learned direct comparisons.",
    ), {"reproduced": np.asarray(True), **replay}


if __name__ == "__main__":
    m.io.save(m.file(9702, "check"), *report())
