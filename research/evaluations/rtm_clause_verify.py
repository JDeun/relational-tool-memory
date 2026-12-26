"""R5983. CPU replay of sealed features, actual interventions and independent costs."""

import numpy as np
import rtm_clause_cost_audit as audit
import rtm_clause_outcome as experiment
import rtm_identifier_verify as replay

d = experiment.d


def check(v, r):
    error = audit.check(*(r[k] for k in ("choice", "bit", "action", "status", "pair")))
    idx = np.argsort(d.feed.shuffle())[96:]
    expected = np.take(v["decisions"], idx, axis=3)
    np.testing.assert_array_equal(r["choice"], expected)
    np.testing.assert_allclose(r["rates"].sum(-1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        r["rates"] @ np.array([0, 1, 2, 0.65])
        + 0.06 * (1 - r["probeRate"][:, :, 0, None]),
        r["cost"],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        r["cost"][:, :, :2].mean(2), r["cost"][:, :, 2], atol=1e-12, rtol=0
    )
    if r["pair"][:, :, 2].min() < 0.4375 - 1e-12:
        raise ValueError("Violated one-bit minimax cost")
    for i in (0, 1):
        keep = True
        for j in (3, 4, 5, 6):
            gap = r["pair"][i, j] - r["pair"][i, 0]
            se = np.sqrt(((gap[0] - gap[0].mean()) ** 2).sum() / 552)
            keep = (
                keep
                and gap[0].mean() >= 0.005
                and gap[0].mean() > 2 * se
                and r["rates"][i, j, 0, 2] + 1e-12 >= r["rates"][i, 0, 0, 2]
                and (gap[1:].mean(-1) >= -0.005 - 1e-12).all()
            )
        if bool(keep) != r["keep"][i]:
            raise ValueError("Adoption gate changed")
        # Compare each term after undoing input shuffle and reversing both
        # the active history and either of two crossed ordering dimensions.
        for j, name in enumerate(("joint", "simple", "interaction")):
            z = {
                "joint": v["margins"][i, 0],
                "simple": v["unbound"][i],
                "interaction": v["interaction"][i],
            }[name]
            diff = (z[0] - z[1])[idx].reshape(24, 4)
            score = (diff[:, 0] - diff[:, 1] - diff[:, 2] + diff[:, 3]) / 8
            np.testing.assert_allclose(score, r["effect"][i, j], atol=1e-12, rtol=0)
    return error


def main():
    for n, mod in ((5976, d.feed.text), (5981, d), (5982, experiment)):
        replay.compare(mod.DEST, d.PINS[n], mod.report()[1])
    v = d.io.load(d.DEST, d.PINS[5981])
    r = d.io.load(experiment.DEST, d.PINS[5982])
    error = check(v, r)
    print(
        "Verified",
        r["status"].size,
        "crossed outcomes,",
        r["pair"].size,
        "costs, maximum difference",
        error,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
