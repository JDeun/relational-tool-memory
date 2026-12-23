"""R8794. Replay priorities, exposure times and stage contrasts independently."""

import numpy as np
import rtm_repair_memodayspare_data as data
from rtm_repair_memodayspare_check import check


def verify(public, logs, truth, score):
    audited = check(public, logs, truth)
    eq = np.testing.assert_array_equal
    close = np.testing.assert_allclose
    for k in (3, 4, 5, 6):
        assert not (
            (logs["calls"][k].sum(-1) > 1) & (logs["use"][k].sum(-1) == 0)
        ).any()
    counts = np.stack([logs["choice"] == truth["source"], logs["calls"], logs["use"]])
    by_arm = np.stack([counts[:, :, j : j + 48].sum((2, 3, 4)) for j in (0, 48)])
    eq(by_arm, score["totals"])
    episodes = np.zeros((2, 2), int)
    phases = np.zeros((2, 2, 4, 3, 7), int)
    masks = np.zeros((96, 128), bool)
    for i, seq in enumerate(truth["regime"]):
        panel = i // 48
        for t in (32, 64, 96):
            old, new = seq[t - 1], seq[t]
            if old == 3 and new < 2:
                d = 1
            elif old < 2 and new == 3:
                d = 0
            else:
                continue
            episodes[panel, d] += 1
            masks[i, t : t + 8] = d == 1
            for z, (a, b) in enumerate(((0, 4), (4, 8), (8, 16), (16, 32))):
                phases[panel, d, z] += counts[:, :, i, t + a : t + b].sum((2, 3))
    eq(episodes, score["episodes"])
    eq(phases, score["phases"])
    n = masks[:48].sum(1) * 8
    diffs = (counts[0, 5, :48] - counts[0, [1, 3], :48]).astype(int)
    effects = (diffs * masks[None, :48, :, None]).sum((2, 3))
    multiplicity = np.stack(
        [
            np.bincount(v, minlength=48)
            for v in np.random.default_rng(879097).integers(48, size=(4096, 48))
        ]
    )
    bootstrap = (effects @ multiplicity.T) / (multiplicity @ n)
    ci = np.percentile(bootstrap, [2.5, 97.5], axis=1).T
    close(score["delta"], effects.sum(1) / n.sum())
    close(score["interval"], ci)
    eq(score["signalPass"], ci[:, 0].min() > 0)
    eligible = (by_arm[:, 0, 5:7] > by_arm[:, 0, 1:3]) & (
        by_arm[:, 1, 5:7] <= by_arm[:, 1, 1:3]
    )
    eq(eligible, score["adopt"])
    return {
        "audited": audited,
        "policyCount": np.asarray(n.sum()),
        "signalPass": np.asarray(ci[:, 0].min() > 0),
        "adopt": eligible,
    }


def report():
    return {
        "run": 8794,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8790, 8794)],
        "layout": "All choices, spare probe responses and transition-window estimates independently verified.",
    }, verify(*map(data.read, range(8790, 8794)))


if __name__ == "__main__":
    data.io.save(data.file(8794, "verify"), *report())
