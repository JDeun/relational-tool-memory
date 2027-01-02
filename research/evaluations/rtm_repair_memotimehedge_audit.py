"""Audit a shared diagnostic by enumerating replies in each of eight states."""

import numpy as np
from rtm_repair_memopair_replay import replay


def _options():
    # In each state four rules say no and four say yes. Keep all 16 ordered
    # assignments, including repeated pairs separated by several states.
    options = []
    for state in range(8):
        q, main, partner = (bool(state & mask) for mask in (4, 2, 1))
        axes = (q, main, partner, main == partner)
        answers = [value for axis in axes for value in (not axis, axis)]
        for no in range(8):
            for yes in range(8):
                if not answers[no] and answers[yes]:
                    options.append((state, no, yes))
    options.sort(key=lambda x: (min(x[1:]), max(x[1:]), x[0]))
    return np.asarray(options, dtype=np.int64).T


def audit(sim, observed):
    """Reconstruct maximin, keep, omit and equal-mixture diagnostics."""
    peaks = replay(sim, observed)["peaks"][:, [0, 2]]
    weight = np.exp(16 * (peaks - peaks.max(axis=2, keepdims=True)))
    prob = weight / weight.sum(axis=2, keepdims=True)
    state, no, yes = _options()
    success = prob[:, :, no] + prob[:, :, yes]
    keep, omit = success[:, 0], success[:, 1]
    worst = np.minimum(keep, omit)
    scores = np.stack((worst, keep, omit, (keep + omit) / 2), axis=1)
    opt = scores.max(axis=-1)
    # Choose in pair-then-state order using the global optimum in each column.
    index = (scores >= opt[..., None] - 1e-12).argmax(axis=-1)
    return {
        "choice": state[index],
        "pick": np.stack((no[index], yes[index]), axis=-1),
        "guarantee": np.take_along_axis(worst, index, axis=1),
        "opt": opt,
    }
