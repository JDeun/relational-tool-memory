"""R6072. Replay the frozen choices, initial equality, endpoint costs and gates."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_trace_audit as audit
import rtm_trace_return_check as check
import rtm_trace_return_score as score

plan = score.plan
feed = plan.feed
PINS = feed.PINS
io = feed.io


def main():
    for n, mod in ((6067, feed), (6070, plan), (6071, score)):
        replay.compare(mod.DEST, PINS[n], mod.report()[1])
    v = io.load(plan.DEST, PINS[6070])
    z = io.load(score.DEST, PINS[6071])
    verified = check.verify(z["state"], v["choice"], z["cost"])
    np.testing.assert_array_equal(verified, z["robust"])
    result = verified.copy()
    for j in range(2, 9):
        idx = np.arange(9)
        idx[[1, j]] = idx[[j, 1]]
        result &= check.verify(z["state"], v["choice"][:, idx], z["cost"][:, idx])
    np.testing.assert_array_equal(result, z["unique"])
    # All current and future directions must be masked before the write.
    k = np.tile(z["keys"], (4, 1, 1))
    c = z["counts"].reshape(-1, 24, 2)
    packed = feed.feed.pack(k, c)
    q = io.load(feed.DEST, PINS[6067])["query"]
    np.testing.assert_array_equal(
        q[np.argsort(feed.order())], packed[:, 16:].reshape(-1, feed.feed.WIDTH)
    )
    err = audit.check_features(k, c, packed, feed.feed.pack)
    np.testing.assert_array_equal(
        v["choice"], v["prob"] * sum(0.7 * (1 - 0.3**t) for t in range(8)) + 0.65 < 2.4
    )
    np.testing.assert_array_equal(
        z["error"][1, :, 16:] < 0.2, z["error"][2, :, 16:] > 0.2
    )
    for i in (1, 2, 3):
        np.testing.assert_array_equal(z["state"][0, :, :16], z["state"][i, :, :16])
        np.testing.assert_array_equal(z["error"][i, :, 16:].min(1), np.full(256, 0.09))
    for key in range(8):
        flag = (z["keys"] @ np.array([4, 2, 1])) == key
        active = z["error"][1][flag].reshape(256, 3)
        np.testing.assert_array_equal(active[:, 0], active[:, 2])
    print(
        "Feature gap",
        err,
        "paired stream costs",
        z["cost"].size,
        "robust",
        verified,
        "unique",
        result,
    )


if __name__ == "__main__":
    main()
