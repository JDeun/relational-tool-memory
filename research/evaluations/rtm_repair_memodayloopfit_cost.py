"""R9747. Synchronized accuracy-normalized latency and incremental memory."""

import numpy as np
import rtm_repair_memodayfocuspair_data as focus
import rtm_repair_memodayloopfit_data as m


def compare(raw, policy, grid, truth, labels, hooks, internal):
    for k in ("order", "steps"):
        np.testing.assert_array_equal(policy[k], raw[k], strict=True)
    ns = raw["ns"]
    scores = raw["scores"]
    if (
        ns.shape != (5, 4, 32, 10, 3)
        or ns.dtype != np.int64
        or (ns[..., :2] <= 0).any()
        or (ns[..., 2] < 0).any()
        or scores.shape != (5, 4, 32, 10, 16)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid timing capture")
    site = np.arange(32)
    b, d = np.divmod(policy["steps"][..., None], 3)
    expected = grid[np.array(m.TIMED_IDS), b, d, (site % 16)[:, None]]
    target = labels[site % 16, :, (truth[0, site // 16, site] < 0).astype(int)]
    hits = ((expected > 0) == target[None, :, None, :]).sum((0, 1, 3))
    if (hits <= 0).any():
        raise ValueError("Cannot normalize timing by zero")
    errors = np.abs(scores.astype(float) - expected).max((0, 1, 2, 4))
    flips = ((scores > 0) != (expected > 0)).sum((0, 1, 2, 4))
    restored = np.array_equal(scores[:, :2], scores[:, 2:])
    valid = bool(restored and hooks and not flips.any() and errors.max() <= 1e-4)
    wall, cpu = np.sort(ns[..., :2].sum((1, 2)), axis=0)[2].T
    peak = ns[..., 2].max((0, 1, 2))
    wins = (
        valid
        and internal
        and all(
            10 * int(wall[0]) * int(hits[j]) <= 9 * int(wall[j]) * int(hits[0])
            and peak[0] <= peak[j]
            for j in (2, 3)
        )
    )
    return {
        "wallMs": wall / 1e6,
        "cpuMs": cpu / 1e6,
        "p95Ms": np.quantile(ns[..., 0], 0.95, axis=(0, 1, 2)) / 1e6,
        "peakBytes": peak,
        "scoreError": errors,
        "flips": flips,
        "restored": np.asarray(restored),
        "valid": np.asarray(valid),
        "hits": hits,
        "perHitMs": wall / 1e6 / hits,
        "wins": np.asarray(wins, dtype=bool),
    }


def report():
    panel, bank, policy, seal, flags = map(m.read, (9737, 9738, 9739, 9744, 9746))
    labels = focus.labels(panel["index"]).reshape(16, 16, 2)
    rows = [
        compare(
            m.read(9742 + i),
            policy,
            seal["scores"][i],
            bank["truth"],
            labels,
            flags["hooks"][i],
            flags["internal"][i],
        )
        for i in range(2)
    ]
    return m.meta(
        9747,
        [9737, 9738, 9739, 9742, 9743, 9744, 9746],
        "First partial history, four phases and 32 sites. Cost per hit uses all 2048 decisions, including errors.",
        arms=m.TIMED,
    ), {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    m.io.save(m.file(9747, "cost"), *report())
