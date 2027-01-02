"""R9730. Resource comparisons conditional on exact binary replay."""

import numpy as np
import rtm_repair_memodayoddbatch_data as m


def evaluate(saved, grid):
    steps = saved["steps"]
    ns = saved["ns"]
    scores = saved["scores"]
    if (
        steps.shape != (4, 32)
        or steps.dtype != np.uint8
        or steps.max() > 8
        or ns.shape != (2, 5, 4, 32, 8, 3)
        or ns.dtype != np.int64
        or (ns[..., :2] <= 0).any()
        or (ns[..., 2] < 0).any()
        or scores.shape != (2, 5, 4, 32, 8, 16)
        or grid.shape != (2, 15, 3, 3, 16, 16)
        or any(
            v.dtype != np.float32 or not np.isfinite(v).all() for v in (grid, scores)
        )
    ):
        raise ValueError("Invalid timing or readout arrays")
    np.testing.assert_array_equal(steps[:2], steps[2:])
    b, d = np.divmod(steps[..., None], 3)
    expected = grid[
        np.arange(2)[:, None, None, None],
        np.arange(8) % 4,
        b,
        d,
        (np.arange(32) % 16)[:, None],
    ][:, None]
    err = np.abs(scores.astype(float) - expected).max((1, 2, 3, 5))
    flips = ((scores > 0) != (expected > 0)).sum((1, 2, 3, 5))
    restored = (scores[:, :, :2] == scores[:, :, 2:]).all((1, 2, 3, 4, 5))
    valid = (err.max(-1) <= 1e-4) & (flips.sum(-1) == 0) & restored
    time = np.sort(ns[..., :2].sum((2, 3)), axis=1)[:, 2]
    wall = time[..., 0]
    peak = ns[..., 2].max((1, 2, 3))
    saves = (
        (10 * wall[:, 4:] <= 9 * wall[:, :4])
        & (peak[:, 4:] <= peak[:, :4])
        & valid[:, None]
    )
    direct = (
        (10 * wall[:, 4] <= 9 * wall[:, 6:].min(1))
        & (peak[:, 4] <= peak[:, 6:].min(1))
        & valid
    )
    return {
        "wallMs": wall / 1e6,
        "cpuMs": time[..., 1] / 1e6,
        "p95Ms": np.quantile(ns[..., 0], 0.95, axis=(1, 2, 3)) / 1e6,
        "peakBytes": peak,
        "scoreError": err,
        "flips": flips,
        "restored": restored,
        "valid": valid,
        "saves": saves,
        "direct": direct,
    }


def report():
    return m.meta(
        9730,
        [9721, 9729],
        "Each packed path against its own separate version, plus packed merge against packed X and Z. No labels used.",
        arms=m.TIMED,
    ), evaluate(m.read(9729), m.prev.read(9721)["originalOdd_scores"])


if __name__ == "__main__":
    m.io.save(m.file(9730, "score"), *report())
