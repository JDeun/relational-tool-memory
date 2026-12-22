"""R7801. Decide when to retain a prior even after a costly verification."""

import numpy as np
import rtm_repair_memointentcheck_policy as old

io, PINS = old.io, old.PINS
REG = "46bd1a9c0a25a6b74db912dacd820f8dfd084431"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memointentnoise-{label}.json"


DEST = file(7801, "policy")
QUALITY = np.arange(11, 20, 2)


def decide(m):
    if m.shape != (2, 64, 2, 2, 6) or not np.isfinite(m).all():
        raise ValueError("Invalid routing history")
    strength = np.minimum(np.abs(m[..., :3]), 1)[..., None, None]
    estimate = 0.5 + 0.5 * strength * np.array([1.0, 0.5])[:, None]
    primary = QUALITY / 20 >= estimate
    B = np.ones_like(primary)
    return np.stack(
        [
            primary,
            B,
            ~B,
            B & (QUALITY / 20 >= 0.5 + 0.5 * strength),
            (30 - QUALITY) / 20 >= estimate,
            B & (QUALITY >= 15),
        ],
        -1,
    )


def report():
    m = io.load(old.mix.DEST, PINS[7792])
    before = io.load(old.DEST, PINS[7795])
    np.testing.assert_array_equal(old.priority(m["margins"]), before["order"])
    np.testing.assert_array_equal(
        before["version"], np.broadcast_to([0, 1], (64, 2, 2))
    )
    return {
        "run": 7801,
        "registration": REG,
        "sources": [PINS[7792], PINS[7795]],
        "layout": "Whether to accept the checked record by model, item, language, request, router, drift, reliability, policy (estimated, always, never, no drift, reversed report, fixed threshold). The actual reply is not an input.",
    }, {"accept": decide(m["margins"]), "quality": QUALITY}


if __name__ == "__main__":
    io.save(DEST, *report())
