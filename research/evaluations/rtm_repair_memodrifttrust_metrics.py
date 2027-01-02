"""R8117. Score adaptive interpretation, rejection and reuse of noisy service records."""

import numpy as np
from rtm_repair_memodriftprobe_metrics import _integers


def _decisions(target, amount, truth, adaptive):
    # The true state determines the target. Only the estimated state selects
    # the two model outputs. Group by service pair and both state indexes.
    hit = (amount[:, :, None] == target[None, :, :, None, :, None]).all(axis=-2)
    key = (np.arange(128)[:, None] // 4) * 16 + 4 * truth + adaptive
    counts = np.stack([np.bincount(panel.ravel(), minlength=32 * 16) for panel in key])
    return np.einsum("spij,mpijk->spmk", counts.reshape(2, 32, 4, 4), hit)


def _ignore(adaptive, truth, obs):
    # The first service uses the high bit. Count only agreement on the
    # observed bit, even when the decision about the other service is wrong.
    shift = 1 - np.arange(24) % 2
    chosen = (adaptive >> shift) & 1
    rejected = chosen != obs
    correct = chosen == ((truth >> shift) & 1)
    eligible = rejected[..., :-2]
    return np.stack(
        [
            v.sum(axis=(1, 2), dtype=np.int64)
            for v in (
                rejected,
                rejected & correct,
                eligible,
                eligible & ~rejected[..., 2:],
            )
        ],
        axis=-1,
    )


def _differences(totals):
    # The first seven columns concern state estimates. The remaining two
    # groups of 19 compare frozen actions at the same adaptive estimate.
    gain = totals[..., :1] - totals[..., [2, 5, 4]]
    scores = totals[..., 7:].reshape(*totals.shape[:-1], 2, 19)
    rivals = np.stack(
        [
            scores[..., 9:].max(axis=-1),
            np.maximum(scores[..., 1], scores[..., 5]),
            np.maximum(scores[..., 2], scores[..., 6]),
        ],
        axis=-1,
    )
    margin = (scores[..., :1] - rivals).reshape(*totals.shape[:-1], 6)
    return np.concatenate((gain, margin), axis=-1) / (128 * 24)


def evaluate(target, amount, truth, reverse, h):
    """Report both panels and apply the preregistered gates only to the switch panel."""
    target = _integers(target, (32, 4, 2), 6, 7)
    amount = _integers(amount, (2, 32, 4, 2, 19), 6, 7)
    shape = (2, 128, 24)
    truth = _integers(truth, shape, 0, 3)
    reverse = _integers(reverse, shape, 0, 1)
    obs = _integers(h["obs"], shape, 0, 1)
    paths = _integers(h["paths"], (*shape, 7), 0, 3)
    belief = h["belief"]
    if (
        belief.shape != (*shape, 3)
        or belief.dtype.kind != "f"
        or not np.isfinite(belief).all()
        or (belief < 0).any()
        or (belief > 1).any()
    ):
        raise ValueError("Expected interpretation probabilities for three filters")
    states = (paths == truth[..., None]).reshape(2, 32, 96, 7).sum(axis=2)
    decisions = _decisions(target, amount, truth, paths[..., 0])
    interpreted = (belief > 0.5 + 1e-12) == reverse[..., None]
    interpret = interpreted.reshape(2, 128, 2, 12, 3).mean(axis=(1, 3))

    # Resample entire service pairs. Repeated copies carry all four paths,
    # all time points, both models and every alternative decision method.
    summary = np.column_stack((states[1], decisions[1].reshape(32, 38)))
    delta = _differences(summary.sum(axis=0))
    draw = np.random.default_rng(811602).integers(32, size=(4096, 32))
    frequency = np.zeros((4096, 32), dtype=np.int64)
    np.add.at(frequency, (np.arange(4096)[:, None], draw), 1)
    interval = np.quantile(_differences(frequency @ summary), [0.025, 0.975], axis=0).T
    passed = (delta >= [0.01] * 3 + [0.02] * 6) & (interval[:, 0] > 0)
    improved = passed[:3].all()
    return {
        "state": states.sum(axis=1) / (128 * 24),
        "rate": decisions.sum(axis=1) / (128 * 24),
        "delta": delta,
        "interval": interval,
        "improved": improved,
        "internal": improved & passed[3:].reshape(2, 3).all(axis=1),
        "ignore": _ignore(paths[..., 0], truth, obs),
        "interpret": interpret,
    }
