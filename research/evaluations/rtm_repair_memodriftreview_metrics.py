"""R8114. Compare the last state and the two decisions after one record review."""

import numpy as np
from rtm_repair_memodriftprobe_metrics import _integers


def _differences(counts):
    """Choose rivals within each resample. Counts end in five state and 38 action totals."""
    state = counts[..., :5]
    actions = counts[..., 5:].reshape(*counts.shape[:-1], 2, 19)
    best = np.stack(
        (
            actions[..., 9:].max(axis=-1),
            np.maximum(actions[..., 1], actions[..., 5]),
            np.maximum(actions[..., 2], actions[..., 6]),
        ),
        axis=-1,
    )
    gain = actions[..., :1] - best
    return (
        np.concatenate(
            (
                state[..., 1:2] - state[..., :1],
                state[..., 1:2] - state[..., 2:].max(axis=-1, keepdims=True),
                gain.reshape(*counts.shape[:-1], 6),
            ),
            axis=-1,
        )
        / 1024
    )


def evaluate(target, amount, truth, states):
    """Score all five policies on the identical 32 paths per service pair."""
    target = _integers(target, (32, 4, 2), 6, 7)
    amount = _integers(amount, (2, 32, 4, 2, 19), 6, 7)
    truth = _integers(truth, (1024,), 0, 3)
    states = _integers(states, (1024, 5), 0, 3)

    pair = np.arange(1024) // 32
    exact = (states == truth[:, None]).reshape(32, 32, 5).sum(axis=1)
    expected = target[pair, truth]
    decisions = amount[:, pair[:, None], states]
    hits = (decisions == expected[None, :, None, :, None]).all(axis=3)
    correct = hits.reshape(2, 32, 32, 5, 19).sum(axis=2)

    # Only the expected-value policy enters the action comparisons. Compress
    # each group before drawing it, preserving all paired results together.
    active = correct[:, :, 1].transpose(1, 0, 2).reshape(32, 38)
    summary = np.column_stack((exact, active))
    delta = _differences(summary.sum(axis=0))
    draw = np.random.default_rng(811303).integers(32, size=(4096, 32))
    multiplicity = np.zeros((4096, 32), dtype=np.int64)
    np.add.at(multiplicity, (np.arange(4096)[:, None], draw), 1)
    sampled = _differences(multiplicity @ summary)
    interval = np.quantile(sampled, (0.025, 0.975), axis=0).T

    passed = (delta >= [0.05] + [0.02] * 7) & (interval[:, 0] > 0)
    improved = passed[:2].all()
    return {
        "state": exact.sum(axis=0) / 1024,
        "rate": correct.sum(axis=1) / 1024,
        "delta": delta,
        "interval": interval,
        "improved": improved,
        "internal": improved & passed[2:].reshape(2, 3).all(axis=1),
    }
