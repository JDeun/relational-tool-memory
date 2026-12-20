"""R5753. Separate the value of older evidence from its effect on frozen memory."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_copies_bound as bound
import rtm_carry_online_budget_confirmation_source_copies_score as prev

score = prev.score
DEST = score.path(5753, "copies_value")
REG = "3e2f0aaba5e17e48406eb2ab65d0c55b52da6d00"
LOCKS = (
    "f4db1f44b301f9fa142d9a087210a6bcf2500dc5f3f5d3a58c34ca8b7aa821aa",
    "689e3308a63ea6689535f2d6e4d1b8fefa2b98e86f2b4eebe0c255ec2c99e76a",
)
ARMS = ("directNoOld", "direct", "new", "group")
KEYS = ("run", "registration", "arms", "fields", "inputDigests")
FIELDS = ("brier", "accuracy")


def inputs():
    v = {}
    for path, lock, names in zip(
        (prev.run.DEST, prev.DEST),
        LOCKS,
        (
            ("layout", "answers", "predictions"),
            ("target", "weights", "signals", "direct", "policies"),
        ),
        strict=True,
    ):
        score.source.prev.verify(path, lock)
        with np.load(path.with_suffix(".npz")) as f:
            np.testing.assert_array_equal(f["ids"], np.arange(4096))
            v.update({k: f[k] for k in names})
    v["matches"] = (v["signals"][:, 1:] == v["signals"][:, :1]).sum(axis=1)
    return v


def observations(v):
    x = v["answers"]
    return np.column_stack((x[:, 3], x[:, 3] ^ x[:, 7] ^ x[:, 0]))


def probabilities(v):
    offsets = observations(v)
    if not np.array_equal(
        v["signals"][:, 1:], v["answers"][:, 9:12] ^ v["answers"][:, :3]
    ):
        raise ValueError("Misaligned receipts")
    q = np.array(
        [bound.posterior(tuple(row[1:]), (4, 4, 4)) for row in v["signals"]],
        dtype=float,
    )[:, None]
    without = np.where(offsets == 0, q, 1 - q)
    new = v["predictions"][:, 1, 2]
    group = v["predictions"][:, 1, 0]
    return np.stack((without, v["direct"], new, group), axis=1)


def weighted(v, p):
    if (
        p.ndim != 3
        or p.shape[::2] != (len(v["weights"]), 2)
        or not ((0 <= p) & (p <= 1)).all()
    ):
        raise ValueError("Expected probabilities by episode, method, goal")
    y = v["target"][:, :, None, :]
    pred = p[:, None, :, :]
    w = v["weights"][:, :, None, None]
    brier = (w * (pred - y) ** 2).sum(axis=1)
    accuracy = (w * np.where(pred == 0.5, 0.5, (pred > 0.5) == y)).sum(axis=1)
    return np.stack([brier, accuracy], axis=-1)


def report():
    v = inputs()
    pred = probabilities(v)
    scores = weighted(v, pred)
    matched = np.arange(4)[:, None] == v["matches"]
    mass = matched @ v["weights"].sum(axis=1)
    conditional = (
        np.stack([scores[mask].sum(axis=0) for mask in matched])
        / mass[:, None, None, None]
    )
    means = conditional.mean(axis=2)
    total = np.average(means, weights=mass, axis=0)
    gain = means[:, ::2, 0] - means[:, 1::2, 0]
    change = means[:, 1::2, 1] - means[:, ::2, 1]
    square = (pred[:, 0] - pred[:, 1]) ** 2
    check = matched @ (v["weights"].sum(axis=1) * square.mean(axis=1)) / mass
    np.testing.assert_allclose(check, gain[:, 0], rtol=0, atol=1e-13)
    np.testing.assert_array_equal(pred[:, 0] > 0.5, pred[:, 1] > 0.5)
    result = {
        "mass": mass / mass.sum(),
        "means": means,
        "byTarget": conditional,
        "totals": total,
        "gain": gain,
        "accuracyChange": change,
    }
    return {
        "run": 5753,
        "registration": REG,
        "inputDigests": LOCKS,
        "arms": ARMS,
        "fields": FIELDS,
        "positiveDirect": bool((gain[:, 0] > 0).all()),
        "sameDirectDecisions": True,
        "monotoneMemoryBenefit": bool((np.diff(gain[:, 1]) >= 0).all()),
        "axes": {
            "means": "agreement count, arm, field",
            "gain": "agreement count, direct and memory, old-excluded minus old-included Brier",
            "accuracyChange": "agreement count, direct and memory, included minus excluded",
        },
        **{k: a.tolist() for k, a in result.items()},
    }, {**result, "predictions": pred, "matches": v["matches"], "scores": scores}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
