"""R7215. Independently reconstruct external controls and their omission ranges."""

import numpy as np
import rtm_repair_gainpair_score as score
from rtm_repair_gainpair_check import rebuild
from rtm_repair_gainpair_counts import rates
from rtm_repair_stopaudit_verify import compare

p, io, PINS = score.p, score.io, score.PINS
DEST = p.file(7215, "verify")
DIRECT = (*range(1, 23), *range(25, 44), *range(49, 149))


def pool(groups):
    if groups.shape[0] != 8:
        raise ValueError("Expected one row per operation")
    total = groups.sum(0)
    return np.concatenate([total[None] / 8, (total - groups) / 7])


def check(index, fixed, grid, full, select, mass, passed):
    bank = np.concatenate([fixed["bank"], grid], 2)
    first = bank[:, 0]
    labels = 1 - 2 * index[:, 2]

    def clean(x):
        points = 1 + x * labels
        return pool(
            np.stack([points[..., index[:, 0] == i].sum(-1) / 32 for i in range(8)])
        )

    prior = clean(fixed["choice"])[..., [0, 1, *range(9, 50)]].max(-1)
    by_mode = [clean(first)]
    for path in (full, select):
        by_mode.append(pool(rates(index, bank, path, mass)[:, 0].mean(1)))
    both = np.stack(by_mode, axis=1)
    best = both[..., DIRECT].max(-1)
    best[:, 0] = np.maximum(best[:, 0], prior)
    diff = both[..., 46] - best
    ok = (diff[0] + 1e-12 >= 0.01) & np.all(diff[1:] > 1e-12, axis=0) & passed[None, :]
    return {
        "mean": both[0],
        "best": best,
        "delta": diff,
        "accepted": ok,
        "both": np.asarray(ok.all()),
    }


def report():
    d, f, full, select, mass, passed = score.inputs()
    grid = io.load(p.DEST, PINS[7213])["grid"]
    for j, name in enumerate(p.src.MODELS):
        raw = io.load(p.src.file(7202 + j, name), PINS[7202 + j])
        if not np.array_equal(grid[j], rebuild(d, raw)):
            raise ValueError("Different direct predictions")
    result = io.load(score.DEST, PINS[7214])
    compare(result, check(d["index"], f, grid, full, select, mass, passed))
    return {
        "run": 7215,
        "registration": p.REG,
        "sources": [
            PINS[n]
            for n in (7160, 7201, 7202, 7203, 7204, 7206, 7207, 7210, 7213, 7214)
        ],
        "layout": "Reconstructed relation terms and episode evidence from support kernels and neutral hidden states. Independent integer counts reselect the best direct comparator after each omission.",
    }, {
        "matched": np.array([grid.size, result["mean"].size]),
        "accepted": result["accepted"],
        "both": result["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
