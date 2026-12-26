"""R5957. Check optimality and reconstruct costs by enumerating report values."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_reliance_projection_audit as audit
import rtm_reliance_response_score as s

p = s.p


def split_check(v, r, out):
    # Recompute each Shapley contribution as the mean of the two
    # differences in squared error over the two possible insertion orders.
    truth = r["truth"]
    y = truth[:, p.policy.fit.OTHER]
    split = np.zeros_like(out["split"])
    shifted = np.zeros_like(out["shiftOnly"])
    for i in range(2):
        w = v["weight"][i, 4, 0]
        a, b = v["conditional"][i, [0, 4]]
        marginal = v["positive"][i, 4][..., None]
        change = a - b
        offset = marginal * change[..., 0, :] + (1 - marginal) * change[..., 1, :]
        for report in (0, 1):
            wrong = truth != (report == 0)
            mass = np.where(
                wrong, r["mass"][:, :, 1, None, None], r["mass"][:, :, 0, None, None]
            )
            joint = p.policy.mix(a, w)[..., report, :]
            direct = p.policy.mix(b, w)[..., report, :]
            base, with_e, with_i, full = [
                np.square(pred - y).mean(-1)
                for pred in (direct, direct + offset, joint - offset, joint)
            ]
            e = (base - with_e + with_i - full) / 2
            t = (base - with_i + with_e - full) / 2
            bought = np.square(np.clip(direct + offset, 0, 1) - y).mean(-1) + 0.04 / 3
            before = np.square(v["prior"][i, 4] - y).mean(-1)
            take = v["mask"][i, 4, 0]
            for k, yes in enumerate((take, np.ones_like(take))):
                shifted[i, k] += (
                    np.einsum("whti,hti->wt", mass, np.where(yes, bought, before)) / 4
                )
                split[i, :, k] += (
                    np.einsum("whti,shti->swt", mass, np.stack([e, t]) * yes) / 4
                )
    for x, y in ((split, out["split"]), (shifted, out["shiftOnly"])):
        np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)


def main():
    for n, mod in ((5955, s.plan), (5956, s)):
        replay.compare(mod.DEST, p.PINS[n], mod.report()[1])
    v = p.io.load(p.DEST, p.PINS[5946])
    r = p.io.load(s.src.DEST, p.PINS[5947])
    a = p.io.load(s.plan.DEST, p.PINS[5955])
    out = p.io.load(s.DEST, p.PINS[5956])
    violation = max(
        audit.check(
            v["prior"][idx],
            v["positive"][idx],
            v["conditional"][idx],
            a["projected"][idx],
        )
        for idx in np.ndindex(2, 11)
    )
    if violation > 1e-12:
        raise AssertionError(violation)
    alt = {**v, "conditional": a["projected"]}
    result = s.src.risk.compute(alt, r)
    err = s.src.audit.check(alt, r["truth"], r["mass"], result["tool"])
    np.testing.assert_allclose(out["tool"], result["tool"][:, :, 0], atol=1e-12, rtol=0)
    split_check(v, r, out)
    print(
        "Projection violation",
        violation,
        "enumeration error",
        err,
        "for",
        result["tool"].size,
        "costs. Split and clipped controls verified.",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
