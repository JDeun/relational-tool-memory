"""R7290. Count half-credits in each language slot before averaging over paths."""

import numpy as np

_PATH = (17, 4, 2, 2, 2, 16)


def _weights(mass):
    """Integrate the calibration outcome and the two possibly repeated errors."""
    mass = np.asarray(mass)
    if (
        mass.shape != (5, 5, 17)
        or mass.dtype.kind not in "iuf"
        or not np.isfinite(mass).all()
        or (mass < 0).any()
        or (abs(mass.sum(-1, dtype=float) - 1) > 1e-12).any()
    ):
        raise ValueError("Invalid calibration probabilities")
    # In 100 attempts, 20 of each probe's outcomes are wrong. The number
    # wrong on only the first (or only the second) is 16, 12, 8, 4 or 0.
    law = np.zeros(_PATH[:-1])
    for mixed, row in zip((16, 12, 8, 4, 0), mass[0], strict=True):
        errors = [[80 - mixed, mixed], [mixed, 20 - mixed]]
        law += np.einsum("c,i,p,ab->cipab", row, [7, 1, 1, 1], [1, 1], errors)
    return law.ravel() / (5 * 10 * 2 * 100)


def reduce_votes(index, f, mass):
    """Audit eight internal readers and 244 direct methods with identical routing."""
    index = np.asarray(index)
    raw, stages, use, calls = (
        np.asarray(f[k]) for k in ("raw", "stages", "use", "calls")
    )
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or raw.shape != (2, 21, 128, 245)
        or raw.dtype.kind != "i"
        or not np.isin(raw, (-1, 0, 1)).all()
        or stages.shape != (*_PATH, 8)
        or stages.dtype.kind not in "iu"
        or not np.isin(stages, range(21)).all()
        or not np.isin(stages[..., 3], (5, 6, 7, 8)).all()
        or use.shape != _PATH
        or use.dtype.kind not in "biu"
        or not np.isin(use, (0, 1)).all()
        or calls.shape != _PATH
        or calls.dtype.kind not in "iu"
        or not np.isin(calls, (0, 1, 2)).all()
    ):
        raise ValueError("Invalid tickets, votes or inspection paths")
    op, language, side = index.astype(np.int64).T
    slot = 2 * op + language
    if not (np.bincount(slot, minlength=16) == 8).all():
        raise ValueError("Expected eight tickets per operation and language")
    w = _weights(mass)
    group = np.zeros((8, 2, 252))
    effects = np.zeros((2, 3, 3))
    clean = np.zeros((2, 6, 245))
    for s in range(16):
        take = slot == s
        # One unit for a tie and two for a correct answer. Direct controls
        # follow the selected intervention even when the middle write is off.
        credit = 1 + raw[:, :, take] * (1 - 2 * side[take, None])
        total = credit.sum(2)
        clean += total[:, [0, 1, 5, 9, 13, 17]] / 2
        steps = stages[..., s, :].reshape(-1, 8)
        chosen, fused = steps[:, 0], steps[:, 3]
        group[s // 2, :, :8] += np.einsum("p,mpj->mj", w, total[:, steps, 0]) / 32
        group[s // 2, :, 8:] += np.einsum("p,mpj->mj", w, total[:, chosen, 1:]) / 32
        # Split gains from losses on each ticket before adding them up.
        internal = credit[..., 0]
        change = internal[:, chosen] - internal[:, fused]
        for n, mask in enumerate((fused == 5, fused >= 7, fused == 6)):
            weights = w[mask]
            diff = change[:, mask]
            effects[:, n, 0] += weights.sum() / 16
            for j, gain in enumerate((np.maximum(diff, 0), np.maximum(-diff, 0)), 1):
                effects[:, n, j] += np.einsum("p,mpt->m", weights, gain) / 256

    frequency = np.array([w @ (use == i).mean(-1).ravel() for i in (0, 1)])
    inspections = 32 + w @ calls.sum(-1).ravel()
    return {
        "group": group,
        "effects": effects,
        "clean": clean,
        "use": frequency,
        "inspections": np.asarray(inspections),
    }
