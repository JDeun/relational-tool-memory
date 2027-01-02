"""R6078. Replay evidence, timing, intervention costs and release criteria."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_trace_audit as audit
import rtm_trace_recheck_check as check
import rtm_trace_recheck_reference as independent
import rtm_trace_recheck_score as score

plan = score.plan
feed = score.feed
PINS = score.PINS
io = score.io


def validate(v, z):
    _, k, c = feed.held(io.load(feed.data.DEST, PINS[6039]))
    np.testing.assert_array_equal(c, z["counts"].reshape(-1, 24, 2))
    gaps = []
    for i in range(2):
        t = plan.prior.old.audit.archived(i)[0]["jointDynamics"]
        w = independent.weights(k, c, t)
        expected = v["weight"][i].reshape(-1, 24)
        np.testing.assert_allclose(w, expected, rtol=0, atol=1e-12)
        gaps.append(abs(w - expected).max())

        def encode(keys, counts, theta=t):
            return plan.update(keys, counts, theta)[0][..., None]

        audit.check_features(k, c, expected[..., None], encode)
        p = v["prob"][i]
        for target, left, right, half in ((0, 1, 2, 3), (12, 7, 11, 13)):
            blend = w.reshape(4, feed.N, 24)[..., 16:]
            np.testing.assert_allclose(
                p[target], p[right] + blend * (p[left] - p[right]), rtol=0, atol=1e-12
            )
            np.testing.assert_array_equal(p[half], (p[left] + p[right]) / 2)
    for w in range(1, 4):
        np.testing.assert_array_equal(
            v["weight"][:, 0, :, :17], v["weight"][:, w, :, :17]
        )
        np.testing.assert_array_equal(
            v["prob"][:, :, 0, :, 0], v["prob"][:, :, w, :, 0]
        )
    np.testing.assert_array_equal(
        v["choice"], v["prob"] * sum(0.7 * (1 - 0.3**t) for t in range(8)) + 0.65 < 2.4
    )
    for key, val in check.verify(z["state"], v["choice"], z["cost"]).items():
        np.testing.assert_array_equal(val, z[key])
    delta = z["cost"] - z["cost"][:, :1]
    np.testing.assert_array_equal(
        z["predicted"], (delta[:, 1, 3].mean(-1) > 0) & (delta[:, 1, 1].mean(-1) < 0)
    )
    d = delta.mean(2)
    np.testing.assert_allclose(
        z["overallSE"],
        np.linalg.norm(d - d.mean(-1, keepdims=True), axis=-1)
        / np.sqrt(feed.N * (feed.N - 1)),
        atol=1e-12,
        rtol=0,
    )
    return max(gaps)


def main():
    for n, mod in ((6073, feed), (6076, plan), (6077, score)):
        replay.compare(mod.DEST, PINS[n], mod.report()[1])
    z = io.load(score.DEST, PINS[6077])
    gap = validate(io.load(plan.DEST, PINS[6076]), z)
    print(
        "Weight gap",
        gap,
        "paired costs",
        z["cost"].size,
        "robust",
        z["robust"],
        "unique",
        z["unique"],
    )


if __name__ == "__main__":
    main()
