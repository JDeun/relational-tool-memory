"""R5948. Check all captures, moments and expected losses under every transition law."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_reliance_score as score

p = score.plan


def acquisition(v):
    # Exact expected squared loss reduction for Bernoulli observation:
    # sum of squared covariances with the noisy reply divided by its variance.
    q = v["estimate"][:, :, None, None]
    for i in range(2):
        for j, idx in ((4, slice(0, 9)), (9, slice(9, 10)), (10, slice(10, 11))):
            a = v["positive"][i, j]
            prior = v["prior"][i, j]
            conditional = v["conditional"][i, j, :, :, 0]
            cov = a[..., None] * (conditional - prior)
            response = a * (1 - q) + (1 - a) * q
            denom = response * (1 - response)
            numerator = (cov**2).sum(-1) * (1 - 2 * q) ** 2
            value = np.divide(
                numerator, denom, out=np.zeros_like(numerator), where=denom > 0
            )
            dest = v["mask"][i, idx]
            np.testing.assert_array_equal(
                np.broadcast_to(value > 0.04, dest.shape), dest
            )
            np.testing.assert_allclose(
                v["value"][i, idx],
                np.broadcast_to(value, dest.shape),
                rtol=0,
                atol=1e-12,
            )


def main():
    data = p.data
    _, r, _, x = data.report()
    replay.compare(data.DEST, p.src.OBS, r)
    replay.compare(data.TEXT, p.PINS[5941], x)
    _, v = p.report()
    replay.compare(p.DEST, p.PINS[5946], v)
    acquisition(v)
    meta, r = score.report()
    replay.compare(score.DEST, p.PINS[5947], r)
    # Capture logs must use different markers, must name the same
    # registered operation context and must reproduce the native messages.
    a, b = r["evidence"], r["targets"]
    assert not set(a[:, 3]) & set(b[:, 3])
    for col in (0, 1, 2, 4, 5, 7):
        np.testing.assert_array_equal(a[:, col], b[:, col])
    print(
        "Verified",
        r["tool"].size,
        "tool costs and",
        v["mask"].size,
        "purchase decisions",
        meta["maxCostError"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
