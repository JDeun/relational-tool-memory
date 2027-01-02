"""R7978. Learn when to suppress one individual write, keeping the joint channel."""

import numpy as np
import rtm_repair_memotransfercheck_data as src
from rtm_repair_memoseparatecheck_score import _collisions
from rtm_repair_memoseparatelearn_fit import RATES, _features, _weights, law, sign
from rtm_repair_memoseparatelearn_policy import inputs

io, PINS = src.io, src.PINS
REG = "846e036aec293b3ea2284b1b16902b0bd012d446"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memogatelearn-{label}.json"


DEST = file(7978, "policy")
METHODS = (
    "internal changed",
    "full",
    "drop old",
    "drop recent",
    "audit",
    "changed magnitude",
    "all examples",
    "external",
    "constant",
    "wide",
    "state wide",
    "disabled",
    "ridge",
    "ridge changed",
    "ridge magnitude",
    "ridge all",
    "ridge drop old",
    "ridge drop recent",
    "ridge audit",
)


def audits():
    i, j = np.indices((13, 13)).reshape(2, -1)
    return i, j, np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))


def training_mass(i, j):
    # P(audits,h,b) and E[1/2-truth | audits,h,b] under the frozen five rates.
    old, recent = RATES.T
    evidence = law(12, old)[i] * law(12, recent)[j] / len(RATES)
    joint = np.zeros((169, 1, 1, 2, 2, 2))
    for truth, h, b in np.ndindex(2, 2, 2):
        pr = (
            (old if h != truth else 1 - old)
            * (recent if b != truth else 1 - recent)
            / 2
        )
        joint[:, 0, 0, h, b, truth] = evidence @ pr
    mass = joint.sum(-1)
    np.testing.assert_allclose(mass.sum(), 1, rtol=0, atol=1e-12)
    return mass, (joint[..., 0] - joint[..., 1]) / (2 * mass)


def candidates(m):
    full = m[..., 0:1]
    return sign(np.concatenate((full, full - m[..., 1:]), -1))


def fit(dev, z):
    m, _ = inputs(dev, z)
    i, j, profile = audits()
    prob, credit = training_mass(i, j)
    weights = np.zeros((3, 3, 2, 14))
    changed = np.zeros((3, 2))
    for reader, row in enumerate(m):
        x = _features(row[profile], i, j).reshape(-1, 13)
        vote = candidates(row)[profile]
        for slot in (0, 1):
            diff = vote[..., slot + 1] - vote[..., 0]
            y = (credit * diff).ravel()
            w = np.broadcast_to(prob, diff.shape).ravel()
            active = (diff != 0).ravel()
            changed[reader, slot] = w[active].sum() / w.sum()
            if active.any():
                weights[reader, :2, slot] = _weights(x[active], y[active], w[active])
            weights[reader, 2, slot] = _weights(x, y, w)[0]
    return weights, changed


def choose(adv, vote):
    if not np.isfinite(adv).all() or adv.shape[-1] != 2:
        raise ValueError("Invalid gains")
    # One vote per displayed pair. No advantage for a change of channel
    # that would leave the verdict unchanged.
    effective = np.where((vote[..., 1:] != vote[..., :1])[..., None, :], adv, 0.0)
    a, b = effective[..., 0], effective[..., 1]
    return np.where(
        (a > 1e-12) & (a - b > 1e-12), 1, np.where((b > 1e-12) & (b - a > 1e-12), 2, 0)
    ).astype(np.int8)


def apply(d, x, weights):
    m, _ = inputs(d, x)
    i, j, profile = audits()
    np.testing.assert_array_equal(x["profile"], profile)
    np.testing.assert_array_equal(x["rates"], RATES)
    if (
        weights.shape != (3, 3, 2, 14)
        or not np.isfinite(weights).all()
        or weights[:, 1, :, 8:].any()
    ):
        raise ValueError("Unexpected regressors")
    actions = []
    for reader, row in enumerate(m):
        vote = candidates(row)
        np.testing.assert_array_equal(
            vote,
            np.take(
                x["vote"][reader if reader < 2 else 0],
                [0, 14, 15] if reader < 2 else [8, 11, 12],
                axis=-1,
            ),
        )
        features = _features(row[profile], i, j)
        w = weights[reader]
        gains = np.einsum("...f,rsf->...rs", features, w[..., 1:]) + w[..., 0]
        actions.append(choose(gains, vote[profile]))
    actions = np.stack(actions)
    _collisions(d, actions)
    return actions


def report():
    dev = io.load(src.baseline.DEST, PINS[7945])
    z = io.load(src.baseline.file(7948, "policy"), PINS[7948])
    weights, changed = fit(dev, z)
    actions = apply(
        io.load(src.DEST, PINS[7966]),
        io.load(src.file(7969, "policy"), PINS[7969]),
        weights,
    )
    return {
        "run": 7978,
        "registration": REG,
        "sources": [PINS[n] for n in (7945, 7948, 7966, 7969)],
        "layout": "Train only on R7945/48. Weights by Qwen/Gemma/ridge, conditional/magnitude-only/all, masked slot, intercept plus thirteen raw slopes. Action by reader, audit pair, tool, order, observed versions, rule. 0 full, 1 suppress old, 2 suppress recent. Existing R7966 development panel.",
    }, {"weights": weights, "changed": changed, "actions": actions}


if __name__ == "__main__":
    io.save(DEST, *report())
