"""Expected Brier costs per tool via conditional first and second moments."""

import numpy as np
import rtm_reliance_policy as policy

PRICE = policy.PRICE


def _risk(prior, pair, w, take, estimate, mass, reply, y):
    # Allocate the two report columns according to the inspected response.
    # An unpurchased report never changes a forecast. No cross-tool pooling.
    if np.any(take & (estimate == 0.5)[:, :, None, None]):
        raise ValueError("Uninformative purchase in selective rule")
    obs = reply[None, None]
    clean = np.where(obs, w[..., 0], w[..., 1])
    wrong = np.where(obs, w[..., 1], w[..., 0])
    same = w[..., 0] == w[..., 1]
    np.testing.assert_array_equal(np.where(obs, clean, wrong), w[..., 0])
    np.testing.assert_array_equal(np.where(obs, wrong, clean), w[..., 1])
    before = np.square(prior - y).mean(-1)
    base = pair[:, :, 1] - y
    step = pair[:, :, 0] - pair[:, :, 1]
    aa = (step**2).mean(-1)
    ab = (step * base).mean(-1)
    bb = (base**2).mean(-1)

    # For either possible report, cost is a quadratic in its posterior
    # weight. Integrate over history only after applying the purchase rule.
    def conditional(z):
        loss = (aa * z + 2 * ab) * z + bb
        return np.where((estimate == 0.5)[:, :, None, None], before, loss) + PRICE / 3

    bought = np.stack([conditional(clean), conditional(wrong)], axis=-1)
    selected = np.where(take[..., None], bought, before[..., None])

    def density(a):
        return np.einsum("phte,whe->pwt", a.mean(3), mass)

    risk = np.stack([density(selected), density(bought)], axis=1)
    count = np.einsum("pht,wh->pwt", take.mean(-1), mass.sum(-1))
    changes = (~same) & take & np.any(abs(step) > 1e-12, axis=-1)
    return risk, count, changes.sum(axis=(1, 2, 3))


def compare(d):
    if d.shape[-1] != 24:
        raise ValueError("Need 24 distinct tools")
    mean = d.mean(-1)
    se = d.std(-1, ddof=1) / np.sqrt(24)
    return mean, se, (mean >= 0.005) & (mean > 2 * se)


def compute(v, events):
    reply, y = events["reply"], events["truth"]
    if (
        reply.shape != (24, 4)
        or y.dtype != bool
        or reply.dtype != bool
        or not np.array_equal(reply, y)
        or not (y.sum(-1) == 2).all()
    ):
        raise ValueError("Independent ground truth and native report disagree")
    truth = y[:, policy.fit.OTHER]
    mass = policy.trust.worlds()["mass"]
    shape = v["prior"].shape[:2]
    tool = np.empty((*shape, 7, 2, 5, 24))
    count = np.empty((*shape, 7, 5, 24))
    touched = np.empty((*shape, 7), int)
    for i, j in np.ndindex(shape):
        tool[i, j], count[i, j], touched[i, j] = _risk(
            v["prior"][i, j],
            v["conditional"][i, j],
            v["weight"][i, j],
            v["mask"][i, j],
            v["estimate"],
            mass,
            reply,
            truth,
        )
    # Verify no information leaks from unbought reports and the no-signal fee.
    skip = ((v["prior"] - truth) ** 2).mean((-2, -1))
    np.testing.assert_allclose(
        tool[:, :, 6, 0],
        np.broadcast_to(skip[:, :, None], tool[:, :, 6, 0].shape),
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        tool[:, :, 6, 1] - tool[:, :, 6, 0], PRICE / 3, atol=1e-12, rtol=0
    )
    d, se, passed = compare(tool - tool[:, :1])
    ds, ss, passes_skip = compare(skip[:, :, None, None, :] - tool[:, :1, 0])
    # Filter, shared schedule and always, on design and volatile worlds.
    qualify = passed[:, 1:, 0, :, 1:3].all(axis=1) & passes_skip[:, :, :, 1:3].all(
        axis=1
    )
    trust_diff, trust_se, trust_passes = compare(tool - tool[:, :, :1])
    return {
        "tool": tool,
        "cost": tool.mean(-1),
        "mass": mass,
        "buyRate": count.mean(-1),
        "buyTool": count,
        "changedWeights": touched,
        "delta": d,
        "se": se,
        "passes": passed,
        "skip": skip,
        "vsSkip": ds,
        "skipSE": ss,
        "qualified": qualify,
        "candidate": np.asarray(qualify.all()),
        "historyGain": trust_diff,
        "historySE": trust_se,
        "historyPass": trust_passes,
    }
