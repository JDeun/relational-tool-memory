"""R5956. Split the joint effect into a prior shift and a reply-dependent term."""

import numpy as np
import rtm_reliance_response as plan
import rtm_reliance_score as src

p = plan.p
DEST = p.data.file(5956, "response-score")


def contributions(residual, offset, interaction):
    common = -(2 * residual + offset + interaction)
    return np.stack((offset * common, interaction * common))


def forecast(pair, w):
    return w[..., None] * pair[..., 0, :] + (1 - w[..., None]) * pair[..., 1, :]


def evaluate(v, a, r):
    if np.any(v["estimate"][0] == 0.5):
        raise ValueError("Filter unexpectedly has an uninformative history")
    mass = p.policy.trust.worlds()["mass"]
    np.testing.assert_array_equal(mass, r["mass"])
    reply = r["reply"]
    truth = r["truth"][:, p.policy.fit.OTHER]
    tool = np.zeros((2, 11, 2, 5, 24))
    shift_only = np.zeros((2, 2, 5, 24))
    split = np.zeros((2, 2, 2, 5, 24))
    blind = ((a["blind"] - truth) ** 2).mean((-2, -1))
    for i, j in np.ndindex(2, 11):
        u = v["prior"][i, j]
        w = v["weight"][i, j, 0]
        mask = v["mask"][i, j, 0]
        for wrong in range(2):
            z = np.where(reply, w[..., wrong], w[..., 1 - wrong])
            pred = forecast(a["projected"][i, j], z)

            def integrate(values, wrong=wrong):
                return np.einsum(
                    "wh,...ht->...wt", mass[:, :, wrong], values.mean((-2, -1))
                )

            for rule, paid in enumerate((mask, np.ones_like(mask))):
                take = paid[..., None]
                fee = take * p.policy.PRICE / 3
                tool[i, j, rule] += integrate(
                    (np.where(take, pred, u) - truth) ** 2 + fee
                )
                if j != 0:
                    continue
                joint, off = v["conditional"][i, [0, 4]]
                direct = forecast(off, z)
                offset = a["offset"][i, 0]
                diff = joint - off
                interaction = (z - v["positive"][i, 0])[..., None] * (
                    diff[..., 0, :] - diff[..., 1, :]
                )
                np.testing.assert_allclose(
                    direct + offset + interaction,
                    forecast(joint, z),
                    rtol=0,
                    atol=1e-12,
                )
                terms = contributions(direct - truth, offset, interaction)
                split[i, :, rule] += integrate(take * terms)
                adjusted = np.clip(direct + offset, 0, 1)
                shift_only[i, rule] += integrate(
                    (np.where(take, adjusted, u) - truth) ** 2 + fee
                )
    raw = r["tool"][:, :, 0]
    np.testing.assert_allclose(split.sum(1), raw[:, 4] - raw[:, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(tool[:, 4], raw[:, 4], rtol=0, atol=1e-12)
    d, se, passed = src.risk.compare(tool - tool[:, :1])
    gain, err, _ = src.risk.compare(split)
    test = passed[:, [4, 6], :, 1:3].all(1)
    return {
        "tool": tool,
        "blind": blind,
        "shiftOnly": shift_only,
        "split": split,
        "gain": gain,
        "gainSE": err,
        "delta": d,
        "se": se,
        "passes": passed,
        "qualified": test,
        "candidate": np.asarray(test.all()),
    }


def report():
    v = p.io.load(p.DEST, p.PINS[5946])
    a = p.io.load(plan.DEST, p.PINS[5955])
    r = p.io.load(src.DEST, p.PINS[5947])
    for k, t in plan.compute(v).items():
        np.testing.assert_array_equal(a[k], t)
    out = evaluate(v, a, r)
    return {
        "run": 5956,
        "sources": [p.PINS[n] for n in (5946, 5947, 5955)],
        "registration": plan.REG,
        "models": p.prior.source.data.plan.MODELS,
        "arms": p.policy.ARMS,
        "rules": ["select", "always"],
        "worlds": p.policy.trust.WORLDS,
        "terms": ["offset", "interaction"],
        "candidate": bool(out["candidate"]),
        "axes": "tool=model,arm,rule,world,tool for projected results. split replaces arm by term. shiftOnly omits arm, blind omits rule and world. Positive delta favors projected joint. Positive gain favors raw joint over off.",
    }, out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p.io.save(DEST, *report())
