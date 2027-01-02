"""R9447. Build cost and allocator peaks at equal full-state outputs."""

import numpy as np
import rtm_repair_memodaychunktrust_qwen as m
import rtm_repair_memodaypolyhistory_qwen as prior


def evaluate(raw, saved, draws):
    ns = raw["ns"]
    baseline = [0, 0, 0, 0, 4, 5, 5, 5]
    reference = [1, 1, 1, 1, 2, 3, 3, 3]
    wall = ns[..., 0] / 1e6
    total = wall.sum(-1)
    mean = total.mean(0)
    time = mean / mean[:, baseline]
    boot = total[draws].mean(1)
    interval = np.moveaxis(
        np.quantile(boot / boot[:, :, baseline], [0.025, 0.975], axis=0), 0, -1
    )
    ms = np.stack(
        (
            mean,
            np.quantile(total, 0.95, axis=0),
            ns[..., 1].sum(-1).mean(0) / 1e6,
            wall[..., 0].mean(0),
            wall[..., 1:].sum(-1).mean(0),
        ),
        axis=-1,
    )
    peak = ns[..., 2].max((0, -1))
    fraction = peak / peak[:, baseline]
    storage = raw["storage"][0]
    scores = raw["scores"]
    original = saved["scores"][:, reference]
    worst = np.maximum(abs(scores - original), abs(scores - scores[:, baseline])).max(
        (0, 2, 3, 4)
    )
    switched = ((scores > 0) != (original > 0)).sum((0, 2, 3, 4))
    state = raw["errors"].max((0, 1))
    restored = (raw["restoration"] == 0).all((0, 1)) & (
        scores[:, :, ::2] == scores[:, :, :1]
    ).all((0, 2, 3, 4))
    valid = (
        restored
        & (state <= 0.001)
        & (worst <= 1e-4)
        & (switched == 0)
        & (storage <= storage[:, baseline]).all((0, 2))
    )
    allowed = (
        valid & (time[-1] <= 1.1) & (interval[-1, :, 1] <= 1.1) & (fraction[-1] <= 0.7)
    )
    return {
        "time": time,
        "interval": interval,
        "ms": ms,
        "peak": peak,
        "fraction": fraction,
        "storage": storage,
        "state": state,
        "error": worst,
        "switched": switched,
        "restored": restored,
        "valid": valid,
        "allowed": allowed,
        "primary": np.asarray(allowed[2]),
    }


def report():
    draws = np.random.default_rng(944701).integers(24, size=(4096, 24))
    results = [
        evaluate(m.read(9445 + i), prior.read(9426 + i), draws) for i in range(2)
    ]
    return {
        "run": 9447,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9426, 9427, 9445, 9446)],
        "seed": 944701,
        "layout": "Per model, length, arm. Nine-stage mean, p95, CPU mean, first and remaining wall ms. Ratios to original cached internal or direct block within the same run. Primary is the 128-row internal build.",
    }, {k: np.stack([a[k] for a in results]) for k in results[0]}


if __name__ == "__main__":
    m.io.save(m.file(9447, "score"), *report())
