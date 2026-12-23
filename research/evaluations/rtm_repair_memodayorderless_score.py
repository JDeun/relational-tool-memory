"""R8989. Score order sensitivity and paired changes in Brier loss."""

import numpy as np
import rtm_repair_memodayorderless_data as data

SEED = 898704
TOL = 1e-12


def summarize(lock, source):
    shape = (3, 256, 64)
    if (
        source.shape != shape
        or source.dtype.kind not in "biu"
        or not np.isin(source, (0, 1)).all()
    ):
        raise ValueError("Expected binary sources across all three regimes")
    p, mask = lock["prob"], lock["mask"]
    if (
        p.shape != (3, 256, 5, 64)
        or p.dtype != np.float64
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Expected five finite float64 probability panels")
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError("Expected a boolean eligibility mask")
    if (np.abs(p[:, :, 4][mask] - 0.5) > TOL).any():
        raise ValueError("Analytic probability is not neutral on an eligible policy")

    target = source[:, :, None, :]
    choice = p > 0.5 + TOL
    swaps = (choice[:, :, 0:4:2] != choice[:, :, 1:4:2]).sum((1, 3))
    movement = np.abs(p[:, :, 0:4:2] - p[:, :, 1:4:2])
    loss = np.square(p - target).mean(-1)
    brier = loss.mean(1)
    # Compute paired loss changes over all 64 policies before resampling worlds.
    improvement = loss[:, :, 0] - loss[:, :, 2]
    gain = brier[:, 0] - brier[:, 2]
    draws = np.random.default_rng(SEED).integers(256, size=(4096, 256))
    bootstrap = improvement[:, draws].mean(-1)
    ci = np.quantile(bootstrap, (0.025, 0.975), axis=1).T
    reduced = (swaps[:, 0] > 0) & (10 * swaps[:, 1] <= swaps[:, 0])
    return {
        "meanHits": (choice == target).sum(-1).mean(1),
        "brier": brier,
        "eligible": mask.sum((1, 2)),
        "swaps": swaps,
        "moved": (movement > TOL).sum((1, 3)),
        "gain": gain,
        "ci": ci,
        "passed": reduced & (gain >= 0.00005) & (ci[:, 0] > 0),
    }


def report():
    seeds = data.read(8987)["seeds"]
    lock = data.read(8988)
    return {
        "run": 8989,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8987, 8988)],
        "seed": SEED,
        "arms": data.ARMS,
        "regimes": data.REGIMES,
        "layout": (
            "Shared, mixed and independent changes. Methods are original, reversed, "
            "corrected, corrected reversed and mixed analytic. Swaps and probability "
            "moves count reversals before and after correction. Gain is original "
            "minus corrected Brier loss across all policies, paired by world."
        ),
    }, summarize(lock, data.labels(seeds))


if __name__ == "__main__":
    data.io.save(data.file(8989, "score"), *report())
