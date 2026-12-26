"""R7639. Measure conditional accuracy and exact expected decoder usage."""

import numpy as np
import rtm_repair_memodisagree_policy as p
from rtm_repair_memojoin_score import holm, signs

io, PINS = p.io, p.PINS
LOCK = "462c8283d26593b7c3d1eb04785c2866682246b019db8e4174c4a05aecc5703f"
COMMIT = "f5c63b7054168804a55bae688deeaceda0ec784e"
DEST = p.file(7639, "score")


def evaluate(z):
    route = z["route"]
    usage = route.mean()
    vote = z["vote"]
    if (
        route.shape != (32, 4)
        or route.dtype.kind != "b"
        or vote.shape != (2, 32, 8, 4, 7)
    ):
        raise ValueError("Changed decisions")
    coin = usage * vote[..., 3] + (1 - usage) * vote[..., 1]
    choices = np.concatenate([vote, coin[..., None]], axis=-1)
    credit = (1 + choices * signs().reshape(1, 32, 8, 4, 1)) * 0.5
    conditional = np.zeros((2, 2, 8))
    for i, mask in enumerate((~route, route)):
        if mask.any():
            conditional[:, i] = credit.transpose(0, 1, 3, 2, 4)[:, mask].mean((1, 2))
    groups = credit.reshape(2, 8, 4, 8, 4, 8).mean((2, 3, 4))
    language = credit.reshape(2, 32, 2, 4, 4, 8).mean((1, 3, 4))
    expected = groups.mean(1)
    np.testing.assert_allclose(
        (1 - usage) * conditional[:, 0] + usage * conditional[:, 1],
        expected,
        rtol=0,
        atol=1.0e-12,
    )
    delta = groups[..., :1] - groups[..., 1:]
    flips = 1 - 2 * ((np.arange(256)[:, None] >> np.arange(8)) & 1)
    prob = (abs(flips @ delta) >= abs(delta.sum(1))[:, None]).mean(1)
    passed = (
        (usage <= 0.5)
        & (prob <= 0.05)
        & (language[..., :1] > language[..., 1:]).all(1)
        & (delta.mean(1) >= 0.01)
    )
    return {
        "expected": expected,
        "conditional": conditional,
        "usage": np.array(usage),
        "double": np.array(z["double"].mean()),
        "groups": groups,
        "language": language,
        "p": prob,
        "adjusted": holm(prob),
        "jointP": prob.max(),
        "passed": passed,
    }


def report():
    if LOCK != PINS[7638]:
        raise ValueError("Changed policy")
    return {
        "run": 7639,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Primary, basic, with positions, joint, route to bilinear, external, additive, matched random. Conditional by direct then routed. Mean usage counts selected paths, not wall time.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
