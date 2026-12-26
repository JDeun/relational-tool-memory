"""R2197. Compare transferred 2B internal responses on identical requests."""

import json
import sys

import numpy as np
import rtm_carry_online_current_postcheck_large as transfer
import rtm_carry_online_current_postcheck_score as prior
import torch

model = prior.model
review = prior.review
PATH = prior.fit.PATH.with_name("rtm-autoresearch-2196-postcheck-large.npz")
SMALL = "10b190dabaefcc40bff03d4e3ac15529456e7c0be9cc3abd2ee65b5cf0ea0804"


def report(lock):
    assert model.sha(PATH) == lock
    source, p, _, use = prior.validate(SMALL)
    assert source == transfer.INPUT and model.sha(prior.fit.WEIGHTS) == transfer.LOCK
    with np.load(PATH) as f:
        assert str(f["revision"]) == transfer.size.REVISION and float(f["scale"]) > 0
        assert str(f["source"]) == source and str(f["weights"]) == transfer.LOCK
        assert tuple(f["names"]) == transfer.NAMES and f["seconds"].shape == (3,)
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        s = f["scores"]
        assert s.shape == (3, 384, 9, 64) and np.isfinite(s).all() and not s[1].any()
        assert not s[:, ~use].any()
    with np.load(prior.data.trial.inputs.PATH) as f:
        for v in s:
            assert (
                prior.data.trial.inputs.twin.prior.prefix.audit(
                    v, f["test_steps"], f["test_flips"]
                )[1]
                < 1e-10
            )
    q = p[prior.NAMES.index("relationOff")]
    large = np.clip(q + np.tanh(s) * (q - p[-1]), 0.0, 1.0)
    np.testing.assert_array_equal(large[1], q)
    raw, masks = review.previous.risks(np.concatenate((p, large)))
    draws = review.paired.draws()

    def compare(delta):
        return {
            k: review.paired.estimate(delta, draws, masks[k])
            for k in prior.previous.PHASES
        }

    ref = raw[: len(p)].copy()
    small = {k: compare(ref[i] - ref[0]) for i, k in enumerate(prior.NAMES) if i}
    for k, v in zip(transfer.NAMES, raw[-3:], strict=True):
        ref[prior.NAMES.index(k)] = v
    primary = {k: compare(ref[i] - ref[0]) for i, k in enumerate(prior.NAMES) if i}
    checks = prior.gates(primary)
    return {
        "run": 2197,
        "source": lock,
        "small": SMALL,
        "revision": transfer.size.REVISION,
        "draws": len(draws),
        "names": list(prior.NAMES),
        "brier": ref.mean((1, 2, 3)).tolist(),
        "primary": primary,
        "gates": checks,
        "largeOverSmall": compare(raw[0] - ref[0]),
        "smallGates": prior.gates(small),
        "pass": all(checks.values()) and all(prior.gates(small).values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
