"""R2153. Check every changed stream from its corrected observation prefix."""

import sys

import numpy as np
import rtm_carry_online_current_utility_delayed as run
import torch

inputs = run.data.inputs
model = run.model
PATH = run.PATH.with_name("rtm-autoresearch-2153-audit.npz")


def audit(lock):
    assert (
        model.sha(run.PATH) == lock
        and model.sha(inputs.old.PATH) == inputs.timeline.SOURCE
    )
    with np.load(run.PATH) as f:
        choices, flips, steps, pred = (
            f[k] for k in ("choices", "flips", "steps", "forecast")
        )
        pred = pred[0]
    with np.load(inputs.old.PATH) as f:
        saved = {k: f[k] for k in ("slots", "steps")}
    errors = np.zeros(choices.shape)
    replays = np.zeros(len(flips), int)
    changed = np.zeros(choices.shape, bool)
    for i, (args, slots, bits) in enumerate(inputs.timeline.held_rows(saved)):
        memo = {}
        np.testing.assert_array_equal(args[3], steps[i])
        for r, mask in enumerate(flips[i]):
            for k, j in enumerate(choices[:, i, r]):
                due = 64 if j < 0 else min(64, steps[i, j] + 2)
                base = pred[-1, i, r]
                submitted = pred[k, i, r]
                np.testing.assert_array_equal(base[:due], submitted[:due])
                if due == 64 or not inputs.old.mix.MASKS[mask, j]:
                    np.testing.assert_array_equal(base, submitted)
                    continue
                fixed = run.data.review.verify.corrected(bits, mask, j)
                key = tuple(fixed)
                if key not in memo:
                    values, _ = inputs.twin.compact.compact(
                        args, slots, fixed, buckets=4, assign=inputs.old.partition
                    )
                    memo[key] = values[1]
                changed[k, i, r] = True
                errors[k, i, r] = abs(submitted[due:] - memo[key][due:]).max()
        replays[i] = len(memo)
        if (i + 1) % 64 == 0:
            print(i + 1, replays.sum(), flush=True)
    assert errors.max() <= 1e-9
    return {
        "source": np.array(lock),
        "maxError": errors,
        "changed": changed,
        "counts": replays,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, audit(sys.argv[1]))
