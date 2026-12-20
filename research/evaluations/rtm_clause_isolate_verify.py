"""R5989. Check residual fit, response orientation, confidence, actions and costs."""

import numpy as np
import rtm_clause_cost_audit as audit
import rtm_clause_isolate_score as s
import rtm_identifier_verify as replay

d = s.d


def measure(v, r):
    idx = np.argsort(d.feed.shuffle())[96:]
    margins = np.take(v["margins"], idx, axis=-1)
    signed = np.sign(margins)
    disagreement = (signed != signed[:, :1]).sum(-1)
    prob = np.take(v["sender"], idx, axis=-1)
    confidence = 0.5 + np.abs(prob - 0.5).mean((2, 3))
    different = (r["choice"] != r["choice"][:, :1]).any(-1).sum((2, 3, 4))
    return disagreement, confidence, different


def verify(v, r):
    train = v["margins"][:, :, :, :64]
    for i in (0, 1):
        fit = np.linalg.lstsq(
            train[i, 4].reshape(-1, 1), train[i, 0].ravel(), rcond=None
        )[0]
        np.testing.assert_allclose(fit[0], v["slope"][i], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            v["margins"][i, 0] + v["margins"][i, 1],
            v["margins"][i, 2],
            atol=1e-12,
            rtol=0,
        )
        diff = r["pair"][i] - r["pair"][i, 0]
        passed = []
        for j in s.CONTROLS:
            x = diff[j]
            se = np.sqrt(((x[0] - x[0].mean()) ** 2).sum() / 552)
            passed.append(
                x[0].mean() >= 0.005
                and x[0].mean() > 2 * se
                and (x[1:].mean(-1) >= -0.005 - 1e-12).all()
                and r["rates"][i, j, 0, 2] + 1e-12 >= r["rates"][i, 0, 0, 2]
            )
        if all(passed) != r["keep"][i]:
            raise ValueError("Adoption mismatch")
    idx = np.argsort(d.feed.shuffle())[96:]
    np.testing.assert_array_equal(r["choice"], np.take(v["decisions"], idx, axis=3))
    raw = np.take(v["margins"], idx, axis=-1)
    z = raw[:, 0] - raw[:, 3]
    np.testing.assert_allclose(
        np.linalg.norm(z, axis=(1, 2)) ** 2
        / np.linalg.norm(raw[:, 0], axis=(1, 2)) ** 2,
        r["normalizedMSE"],
        atol=1e-12,
        rtol=0,
    )
    return audit.check(*(r[k] for k in ("choice", "bit", "action", "status", "pair")))


def main():
    for n, mod in ((5987, s.plan), (5988, s)):
        replay.compare(mod.DEST, d.PINS[n], mod.report()[1])
    v = d.io.load(s.plan.DEST, d.PINS[5987])
    r = d.io.load(s.DEST, d.PINS[5988])
    gap = verify(v, r)
    disc, conf, choices = measure(v, r)
    print(
        "Product sign discrepancies",
        disc[:, 4].tolist(),
        "confidence",
        conf[:, [0, 4]].tolist(),
    )
    print(
        "Checked",
        r["status"].size,
        "actions, product choice changes",
        choices[:, 4],
        "cost error",
        gap,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
