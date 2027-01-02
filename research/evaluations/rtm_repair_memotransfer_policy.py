"""R7665. Transfer a verified source across tools only on joint disagreements."""

import numpy as np
import rtm_repair_memoconfirm_policy as prior

io, PINS = prior.io, prior.PINS
REG = "bb705ecdf41c424ff4b0c9d73df9c49c4d652c6a"
Q = np.array([0.9, 0.5, 0.1])
METHODS = (
    "audit transfer",
    "coin",
    "same source",
    "opposite source",
    "known dependence",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotransfer-{label}.json"


DEST = file(7665, "policy")


def weigh(q):
    if q < 0 or q > 1:
        raise ValueError("Invalid concordance")
    # Each incident has fresh source identities. The joint distribution is
    # over paired errors after integrating those two latent identities.
    risk = prior.RISK / 100
    src = np.array([[q, 1 - q], [1 - q, q]]) * 0.5
    return risk.T @ src @ risk


def decisions(events):
    if events.shape != (2, 4, 64, 2, 3):
        raise ValueError("Incomplete intervention table")
    # Collapse the two tool worlds to observed agreement and local audit success.
    flag = events[..., 0] != events[..., 1]
    fresh = events[..., 1] == events[..., 2]
    for data in [flag, fresh]:
        np.testing.assert_array_equal(
            data, np.broadcast_to(data[0, :, 0, 0][None, :, None, None], data.shape)
        )
    both = flag[0, :, 0, 0]
    success = fresh[0, :, 0, 0]
    signs = np.where(
        both[:, None] & both[None, :],
        np.where(success[:, None] == success[None, :], 1, -1),
        0,
    )
    slot = 0.5 + 0.5 * (both.astype(float)[:, None] - both.astype(float)[None, :])
    w = np.stack([weigh(q) for q in Q])
    counts = np.stack([w[:, signs == s].sum(1) for s in (-1, 0, 1)], 1)
    h = np.ones((3, 1))
    for _ in range(8):
        h = np.stack([np.convolve(a, b) for a, b in zip(h, counts, strict=True)])
    return {
        "follow": (1 + np.sign(np.arange(-8, 9))) / 2,
        "history": h,
        "score": signs,
        "checkLeft": slot,
        "weight": w,
        "repeatCorrect": success,
        "conflict": both,
        "methods": np.asarray(METHODS),
    }


def report():
    z = io.load(prior.DEST, PINS[7662])
    return {
        "run": 7665,
        "registration": REG,
        "sources": [PINS[7662]],
        "layout": "Eight past signed double conflicts. Follow decisions span -8 through 8. One current trusted check chosen by observed conflict only.",
    }, decisions(z["events"])


if __name__ == "__main__":
    io.save(DEST, *report())
