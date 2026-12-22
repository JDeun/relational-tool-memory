"""R7873. Reconstruct additive votes with a shared unedited reference."""

import numpy as np
import rtm_repair_memorevise_policy as prior

io, PINS, src = prior.io, prior.PINS, prior.src
REG = "9c0f08d6f2ecfe4db5deb8fa876310949d7f1fac"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorevisejoint-{label}.json"


DEST = file(7873, "policy")


def policy(z):
    m = z["margins"]
    if m.shape != (2, 64, 2, 2, 2, 15) or not np.isfinite(m).all():
        raise ValueError("Expected 15 signed margins")
    np.testing.assert_array_equal(prior.sign(m), z["vote"])
    extra = m[..., [10, 8]] + m[..., [11, 9]] - m[..., 7:8]
    residual = m[..., [0, 10]] - extra
    vote = prior.sign(np.concatenate([m, extra], -1))
    return {"vote": vote, "extra": extra, "residual": residual}


def report():
    return {
        "run": 7873,
        "registration": REG,
        "sources": [PINS[7861]],
        "methods": (*prior.METHODS, "add records and joint", "add records"),
        "layout": "Add signed margins and subtract duplicate native. Residual full minus sum, paired records minus sum.",
    }, policy(io.load(prior.DEST, PINS[7861]))


if __name__ == "__main__":
    io.save(DEST, *report())
