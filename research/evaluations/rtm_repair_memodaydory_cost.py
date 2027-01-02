"""R9756. Synchronized Dory batch costs and estimated cost per stale hit."""

import numpy as np


def compare(timed, mean, sql):
    captures = [timed[k] for k in ("ns", "peak", "baseline", "reserved")]
    if any(
        x.shape != (2, 5, 32) or x.dtype.kind not in "iu" or (x <= 0).any()
        for x in captures
    ):
        raise ValueError("Expected 32 positive batch counters per timed path")
    ns, peak, baseline, reserved = captures
    if (
        (peak < baseline).any()
        or (reserved < peak).any()
        or mean.shape != (2, 3, 9)
        or not ((mean >= 0) & (mean <= 512)).all()
        or sql.ndim != 6
        or not len(sql)
        or sql.shape[1:] != (3, 2, 4, 3, 2)
        or sql.dtype.kind not in "iu"
        or (sql <= 0).any()
    ):
        raise ValueError("Invalid memory counters, stale hit counts or lookup timings")
    # The timed grid covers 32 batches of eight. Scale the full cost, including
    # incorrect predictions, to match a 512-question world.
    batch = ns.mean(-1) / 1e6
    wall = batch * 64
    hits = mean[:, 1, :5]
    per_hit = np.divide(wall, hits, out=np.full_like(wall, np.inf), where=hits > 0)
    allocated = peak.max(-1)
    wins = (
        np.isfinite(per_hit[:, :1])
        & (per_hit[:, :1] <= per_hit[:, 2:4])
        & (allocated[:, :1] <= allocated[:, 2:4])
    )
    # Only the preselected first SQL policy is used, once per 32-site world.
    shared = sql[..., 0, :]
    return {
        "batchMs": batch,
        "p95Ms": np.quantile(ns, 0.95, axis=-1) / 1e6,
        "wallMs": wall,
        "hits": hits,
        "perHitMs": per_hit,
        "hitsPerSecond": hits * 1000 / wall,
        "peakBytes": allocated,
        "baselineBytes": baseline.max(-1),
        "extraBytes": (peak - baseline).max(-1),
        "reservedBytes": reserved.max(-1),
        "sqlMs": shared.mean((0, 2)) / 1e6,
        "sqlP95Ms": np.quantile(shared, 0.95, axis=(0, 2)) / 1e6,
        "wins": wins,
        "efficient": wins.all(1),
    }


def report():
    import rtm_repair_memodaydory_data as m

    sql, timed, score = map(m.read, (9750, 9753, 9755))
    return m.meta(
        9756,
        [9750, 9753, 9755],
        "Loop count (1,2) by timed arm. Batch mean/p95 ms from 32 batches of eight, "
        "wallMs extrapolated to 512, hits from stale half-copy histories, perHitMs "
        "and hitsPerSecond estimated with these means. Peak, baseline, extra and "
        "reserved are byte maxima. Wins compares perHitMs and total allocated peak "
        "to direct X and Z separately, efficient requires both. SQL is excluded. "
        "First-plan sqlMs and sqlP95Ms are per eight-read policy execution by "
        "copy rate, phase, wall/CPU, summarized over histories and twins.",
        arms=m.TIMED,
    ), compare(timed, score["mean"], sql["ns"])


if __name__ == "__main__":
    import rtm_repair_memodaydory_data as m

    m.io.save(m.file(9756, "cost"), *report())
