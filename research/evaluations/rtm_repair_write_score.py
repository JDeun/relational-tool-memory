"""R6189. Evaluate every policy on the same prefix evidence and include its price."""

import numpy as np
import rtm_repair_invert_score as prior
import rtm_repair_write_actions as actions
import rtm_repair_write_check as check

plan = actions.plan
io = plan.io
PINS = plan.PINS
DEST = plan.data.file(6189, "write-score")
ARMS = (*actions.ARMS, *prior.policy.READERS)
METRICS = ("error", "buy", "cost")


def block(suffix, mass, first):
    # The mandatory prefix has one paid report per request.
    avg = (12 * first + 52 * np.einsum("...akm,...k->...am", suffix, mass)) / 64
    return np.concatenate((avg, avg[..., :1] + 0.04 * avg[..., 1:]), -1)


def by_orientation(pre, x, p, b, s, z, reverse):
    w = s[pre + "_weight"] / 3
    w = w[:, ::-1] if reverse else w
    terminal, match = prior.terminal(pre, p, b, w)
    key = pre + str(reverse)
    np.testing.assert_allclose(match, z[key + "match"], atol=1e-12)
    mass = z[key + "mass12"][:, :, 0]
    suffix = prior.apply(x[pre + "_action"], terminal)
    common = np.concatenate([suffix, z[key + "suffix12"]], 2)
    values = block(common, mass, terminal[:, 2].sum(0))
    np.testing.assert_allclose(
        values[:, :, 5],
        z["value"][0, plan.COHORTS.index(pre), reverse, :, :, 0, :3],
        atol=1e-12,
    )
    return values


def report():
    sources = (
        (6188, actions),
        (6179, prior.policy),
        (6180, prior.actions),
        (6175, prior.source),
        (6181, prior),
    )
    x, p, b, s, z = [io.load(m.DEST, PINS[n]) for n, m in sources]
    common = []
    errors = []
    for pre in plan.COHORTS:
        vals = np.stack([by_orientation(pre, x, p, b, s, z, r) for r in (0, 1)])
        for seed, i in np.ndindex(2, 2):
            errors.append(
                check.verify(
                    p[pre + "_initial"][seed, i, 0],
                    s[pre + "_weight"] / 3,
                    x[pre + "_action"][seed, i, :4],
                    vals[:, seed, i, :4],
                )
            )
        common.append(vals)
    common = np.stack(common)
    primary = common.copy()
    primary[..., 5:, :] = z["value"][0, ..., :3]
    if primary.shape != (2, 2, 2, 2, 11, 3):
        raise ValueError("Metric axes")
    return {
        "run": 6189,
        "registration": plan.REG,
        "sources": [PINS[n] for n, _ in sources],
        "arms": ARMS,
        "metrics": METRICS,
        "layout": "Cohort, orientation, seed, backbone, arm, metric. Primary reuses R6181's six original readers each with its own prefix. Common uses the same joint prefix for every suffix. Avg removes orientation.",
    }, {
        "primary": primary,
        "common": common,
        "avg": primary.mean(1),
        "error": np.array(errors),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
