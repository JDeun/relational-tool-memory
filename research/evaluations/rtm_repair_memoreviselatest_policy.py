"""R7876. Move a newly re-executed record to the end of the observation sequence."""

import numpy as np
import rtm_repair_memoreviseprobe_policy as probe

src, io, PINS = probe.src, probe.io, probe.PINS
REG = "e66999aa4070277490c3e6b19a4c913720bc2146"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoreviselatest-{label}.json"


DEST = file(7876, "policy")
NAMES = (
    "refresh last",
    "original order",
    "audit last",
    "random last",
    "relevance last",
    "random order",
)


def policy(x):
    q = x["older"]
    if q.shape != (64, 2, 2, 2, 5, 7) or not ((q >= 0) & (q <= 1)).all():
        raise ValueError("Missing selection probabilities")
    np.testing.assert_array_equal(x["rates"], probe.RATES)
    return {
        "older": q[..., [0, 0, 1, 3, 2, 0]],
        "last": np.array([1.0, 0.0, 1.0, 1.0, 1.0, 0.5]),
        "rates": probe.RATES,
    }


def report():
    return {
        "run": 7876,
        "registration": REG,
        "sources": [PINS[7867]],
        "policies": NAMES,
        "layout": "Selection of earlier record to refresh. Place refreshed value last except policy 1 preserves chronology and policy 5 randomizes placement.",
    }, policy(io.load(probe.DEST, PINS[7867]))


if __name__ == "__main__":
    io.save(DEST, *report())
