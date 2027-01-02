"""R6406. Estimate the price of inconsistent choices when evidence reverses."""

import numpy as np
import rtm_repair_focus_score as score

policy = score.policy
io = score.io
PINS = score.PINS
DEST = score.data.file(6406, "reverse")


def opposite(v):
    lookup = {tuple(x): i for i, x in enumerate(v["part"])}
    ix = np.array([lookup[tuple(-x)] for x in v["part"]])
    np.testing.assert_array_equal(ix[ix], np.arange(len(ix)))
    return ix


def report():
    c, z, b, v, a, p, _ = score.inputs()
    old = io.load(score.DEST, PINS[6402])
    reverse = opposite(v)
    zero = np.abs(v["part"].sum(-1)) < 1e-14
    primary = p["choice"][:, :, 0]
    opposite_choice = primary[..., reverse]
    # Random tie breaking is independent on the two reads.
    inconsistent = ((1 + primary * opposite_choice) / 2).mean(-2)
    raw = np.stack(
        [
            io.load(score.data.file(n, "apply-" + name), PINS[n])["margin"][:, 0]
            for n, name in enumerate(policy.MODELS, 6398)
        ]
    )
    np.testing.assert_array_equal(np.sign(raw), primary)
    sym = np.sign(raw - raw[..., reverse])
    np.testing.assert_array_equal(sym, -sym[..., reverse])
    cost = score.choices_costs(a["family"], sym[:, :, None], old["topic"], old["point"])
    weights = np.broadcast_to((~zero).astype(float), inconsistent.shape)
    metric = np.stack([weights, inconsistent * weights], 2)
    tests = np.concatenate([cost, np.repeat(metric[..., None], 2, axis=-1)], 2)
    raw_rates = np.stack(
        [
            score.aggregate(
                c,
                z,
                b,
                v,
                score.prior.shift.masses(c, z, e, r),
                tests,
                np.zeros(3, int),
            )
            for e, r in old["grid"]
        ],
        axis=3,
    )
    return {
        "run": 6406,
        "registration": policy.CONTROL_REG,
        "sources": [
            PINS[k] for k in (6376, 6378, 6380, 6383, 6394, 6398, 6399, 6400, 6402)
        ],
        "layout": "Probability of not changing the inspection under a sign reversal given a nonzero direction. Diagnostic symmetric choice uses two opposite reads, so cannot be substituted into the primary comparison.",
    }, {
        "opposite": reverse,
        "weight": raw_rates[:, :, 1],
        "failure": raw_rates[:, :, 2] / raw_rates[:, :, 1],
        "sym": raw_rates[:, :, 0],
        "gain": raw_rates[:, :, 0] - old["rate"][:, :, 0],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
