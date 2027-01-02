"""R9249. Compare complete correction cycles under an equal source-score budget."""

import numpy as np
import rtm_repair_memodaypaircache_measure as m


def grade(raw, reference, direction, hits):
    y = raw["scores"]
    expected = reference[:, None]
    axes = (0, 3, 4, 5, 6)
    error = np.abs(y - expected).max(axes)
    wrong = np.count_nonzero((y > 0) != (expected > 0), axis=axes)
    restored = (y[:, :, :, 0] == y[:, :, :, -1]).all((0, 3, 4, 5))
    signs = (raw["relation"] == direction).all((0, 3, 4, 5))
    storage = (
        (raw["bytes"] == np.array([0, 4096]))
        & (raw["evidence"] == 6656)
        & (raw["shared"] == 3 * 1024**2)
    )
    valid = (error <= 1e-4) & (wrong == 0) & restored & signs & storage
    wall = raw["wall"]
    if (wall <= 0).any() or (raw["cpu"] <= 0).any():
        raise ValueError("Nonpositive duration")

    def summary(clocks):
        elapsed = np.stack([clocks[..., 3], clocks.sum(-1)], axis=-1)
        savings = 1 - elapsed[..., 1, :] / elapsed[..., 0, :]
        rate = hits.sum(1) / elapsed[..., 1, 1]
        return savings, rate[..., 0, None] / rate[..., 2:] - 1

    sums = wall.sum(0)
    saving, relative = summary(sums)
    draws = np.random.default_rng(924901).integers(24, size=(4096, 24))
    ci, rel_ci = [
        np.moveaxis(np.quantile(a, [0.025, 0.975], axis=0), 0, -1)
        for a in summary(wall[draws].sum(1))
    ]
    times = np.column_stack((sums[:, 0, 3], sums[:, 0].sum(1)))
    cached = np.column_stack((sums[:, 1, 3], sums[:, 1].sum(1)))
    faster = valid.all(1)[:, None] & (cached * 10 <= times * 9) & (ci[:, :, 0] > 0)
    wins = valid.all() and (relative > 0).all() and (rel_ci[:, 0] > 0).all()
    ms = wall.mean(0) / 1e6
    total = ms.sum(2)
    return {
        "maxError": error,
        "mismatch": wrong,
        "valid": valid,
        "hits": hits,
        "wallMs": ms,
        "cpuMs": raw["cpu"].mean(0) / 1e6,
        "p95Ms": np.quantile(wall, 0.95, axis=0) / 1e6,
        "totalMs": total,
        "good": hits.sum(1)[:, None] * 1000 / total,
        "saving": saving,
        "ci": ci,
        "faster": faster,
        "relative": relative,
        "relCI": rel_ci,
        "wins": np.asarray(wins),
    }


def report():
    policy = m.only.read(9239)
    stages = [0, 0, 1, 2]
    arms = [0, 1, 3, 4]
    ref = policy["scores"][stages][:, arms].swapaxes(0, 1)
    hits = m.only.read(9240)["hits"][stages][:, arms].T
    return {
        "run": 9249,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9239, 9240, 9248)],
        "arms": m.ARMS,
        "seed": 924901,
        "layout": "Arm by recompute / cache. Stage timing per 512; paired elapsed savings for correction and then complete cycle. Cached correct actions per second relative to cached direct alternatives. Time intervals conditional on the same inputs.",
    }, grade(m.read(9248), ref, policy["direction"][stages], hits)


if __name__ == "__main__":
    m.io.save(m.file(9249, "score"), *report())
