"""R2841–2846. Recover directional evidence on five previously scored panels."""

import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_pool_response_write_fit as fit
import rtm_carry_online_current_verification_regimes as archive
import torch

data = fit.prior.data
tree = data.tree
TRIALS = archive.TRIALS
PATHS = {
    n: fit.PATH.with_name(f"rtm-autoresearch-{2842 + i}-response-panel.npz")
    for i, n in enumerate(TRIALS)
}


def compute(n, d, j, combined):
    reference = archive.reference
    law = tree.mix.priors()[-1]
    baseline = reference.baseline(d, j)
    errors = []
    values = []
    stats = []
    with patch.object(reference, "panel", TRIALS[n].panel):
        for i, (args, slots, bits) in enumerate(reference.rows()):
            steps, flips = d["steps"][i], d["flips"][i]
            np.testing.assert_array_equal(args[3], steps)
            raw = tree.tree(args, slots)
            original = int(bits @ (1 << np.arange(8)))
            moments = []
            for start in (2, 10):
                branch = np.vstack([raw[:2], raw[start : start + 8]])
                b, f, s = tree.old.marginal(branch, steps, original, flips, j[i], law)
                tree.old.validate(s, b[:, None], f)
                moments.append(s)
            stats.append(np.stack(moments, -2))
            v, e = data.branches(raw, steps, original, flips, j[i], law, 64)
            gap = abs(v[..., 0] - np.where(v[..., 3] > 0, moments[0][..., 2], 0)).max()
            check = [
                gap,
                e,
                abs(f - baseline[i]).max(),
                abs(moments[0] + moments[1] - combined[i]).max(),
            ]
            assert max(check) < 1e-11
            errors.append(check)
            values.append(v)
            if (i + 1) % 32 == 0:
                print(n, i + 1, flush=True)
    a = np.stack(values)
    stats = np.stack(stats)
    assert a.shape == (256, 9, 4, 64, 4) and stats.shape == (256, 9, 4, 64, 2, 4)
    packed = np.concatenate([a, stats.reshape(*a.shape[:-1], 8)], -1)
    count, err = fit.prior.score.trial.prefix.audit(
        packed.swapaxes(2, 3), d["steps"], d["flips"]
    )
    assert count > 0 and err < 1e-10
    return a, stats, np.array([*np.max(errors, axis=0), count, err])


def prepare(n):
    path = PATHS[n]
    assert not path.exists()
    d, _, _, j, key = archive.inputs(n)
    combined = archive.verify(n, d, j, key)
    a, stats, c = compute(n, d, j, combined)
    fit.model.save(
        path,
        {
            "trial": np.array(n),
            "source": np.array(key),
            "combined": np.array(fit.model.sha(archive.PATHS[n])),
            "checks": c,
            "evidence": a,
            "stats": stats,
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare(int(sys.argv[1]))
