"""R7820. Evaluate a change in source quality with a fixed audit budget."""

import numpy as np
import rtm_repair_memofieldshift_policy as p
from rtm_repair_memofieldaudit_score import one
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "5dc85dbe51d6417302733b3b980b3733bffdb172e983d841aec4e705b1966d81"
COMMIT = "e53826a5ddf09ad02f7151f464beb964d82aded7"
DEST = p.file(7820, "score")


def integrate(data, a):
    return np.stack(
        [
            np.stack(
                [
                    one(data, rate, q / 20, a[..., i, j, :])
                    for j, q in enumerate(p.QUALITY)
                ],
                2,
            )
            for i, rate in enumerate(p.DRIFT)
        ],
        2,
    )


def evaluate(data, z):
    a = z["accept"]
    if a.shape != (2, 2, 64, 2, 2, 3, 2, 5, 8) or not ((a >= 0) & (a <= 1)).all():
        raise ValueError("Invalid policy")
    np.testing.assert_array_equal(z["quality"], p.QUALITY)
    np.testing.assert_array_equal(z["drift"], p.DRIFT)
    g = np.stack([integrate(data, v) for v in a])
    np.testing.assert_allclose(g[0, ..., 2, :], g[1, ..., 2, :], atol=1e-12, rtol=0)
    np.testing.assert_allclose(g[..., 3, 4], 1, atol=1e-12, rtol=0)
    overall = g.mean(2)
    avg = g.mean((3, 4))[:, :, :, 0]
    diff = avg[:, :, :, 0] - avg[:, :, :, 1]
    gain = diff.mean(2)
    tests = adjusted(diff[1][..., [0, 2]])
    switch = (
        (tests <= 0.05).all(1)
        & (gain[1, :, 0] >= 0.01)
        & (gain[1, :, 2] >= 0.005)
        & (gain[1, :, 3] >= -0.005)
    )
    keep = switch & (gain[0, :, 2] >= -0.0025)
    mix = avg.mean(0)[..., 2]
    gap = mix[..., :1] - mix[..., 5:7]
    other = adjusted(gap)
    mixed = (other <= 0.05).all(1) & (gap.mean(1) >= 0.001).all(1)
    return {
        "groups": g,
        "overall": overall,
        "summary": overall.mean((2, 3)),
        "gain": gain,
        "adjusted": tests,
        "switch": switch,
        "keep": keep,
        "gap": gap.mean(1),
        "againstSingle": other,
        "mixed": mixed,
    }


def report():
    if LOCK != PINS[7819]:
        raise ValueError("Gates changed")
    return {
        "run": 7820,
        "registration": p.REG,
        "sources": [PINS[7810], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Regime, model, family, drift, quality, selector, policy, metric (version, both versions, individual output, both outputs, acceptance). Tests for reversed history vs pooled, separately for mixing vs each constituent under equal regimes.",
    }, evaluate(io.load(p.prior.DEST, PINS[7810]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
