"""R6357. Competing ways of using a possibly wrong most recent observation."""

import numpy as np
import rtm_repair_dual_verify as verify

data = verify.data
io = verify.io
policy = verify.policy
PINS = verify.PINS
DEST = data.file(6357, "trust")
REG = "c4d5cc96361f2d6dd772a04b30e7db995b395407"
ERROR = np.array([0.0, 0.25, 0.50])
MODES = ("trust", "ignore", "temper", "recover")


def shrink(scores, prior, error):
    """Posterior average over the two compatible histories given the seen record."""
    if not 0 <= error <= 1 or prior.shape != (64,) or np.any(prior <= 0):
        raise ValueError("Need a valid noise level and both possible records")
    other = np.arange(64) ^ 1
    a = (1 - error) * prior
    b = error * prior[other]
    return (scores * a + scores[..., other] * b) / (a + b)


def choices(scores, prior, error):
    other = np.arange(64) ^ 1
    observed = np.stack(
        [scores < 0, shrink(scores, prior, 0.5) < 0, shrink(scores, prior, error) < 0]
    )
    right = np.concatenate([observed, (scores < 0)[None]])
    wrong = np.concatenate([observed[..., other], (scores < 0)[None]])
    return np.stack([right, wrong])


def report():
    p = io.load(policy.DEST, PINS[6352])
    law = io.load(policy.previous.ex.dev.DEST, PINS[6311])["law"].mean(0)
    prior = law.sum(-1)
    gate = np.stack([choices(p["scores"], prior, e) for e in ERROR])
    np.testing.assert_equal(gate[0, :, 0], gate[0, :, 2])
    np.testing.assert_equal(gate[-1, :, 1], gate[-1, :, 2])
    np.testing.assert_equal(gate[:, 0, 1], gate[:, 1, 1])
    np.testing.assert_equal(gate[:, 0, 3], gate[:, 1, 3])
    return {
        "run": 6357,
        "registration": REG,
        "sources": [PINS[6311], PINS[6352]],
        "modes": MODES,
        "arms": policy.ARMS,
        "layout": "Indexed by error rate, faithful or inverted receipt, policy mode, model, seed, method, request, linkage, true history. The decision indexes only the seen history except for paid recovery. No target key used in the decision.",
    }, {"choice": gate, "prior": prior, "error": ERROR}


if __name__ == "__main__":
    io.save(DEST, *report())
