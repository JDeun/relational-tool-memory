"""R6017. Verify intervention odds, changed decisions and conflict outcomes."""

import numpy as np
import rtm_doubt_score as experiment
import rtm_patch_verify as old

d = experiment.d


def contributions(v, r):
    ids = np.argsort(experiment.plan.feed.prev.source.base.mix())
    order = np.r_[ids, ids + 96]
    bit = np.array([-1, 1])[:, None]
    mass = old.profile.weights(*experiment.CASES[0])
    result = np.zeros((2, 2, 7))
    past = d.io.load(experiment.plan.feed.prev.DEST, d.PINS[6005])
    for i, name in enumerate(d.feed.MODELS):
        conflict = past[name + "_prior"][order][None, :] * bit < 0
        for b, h, j, t in np.ndindex(2, 4, 4, 4):
            y = r["status"][i, 2:4, :, b, h, j::4, :, t].reshape(2, 48, 4)
            a, c = y
            loss = np.array([0, 1.0, 2.0, 0.65])
            differences = (
                (r["choice"][i, 2, :, b, h, j::4] != r["choice"][i, 3, :, b, h, j::4])
                .any(-1)
                .reshape(48, 4)
            )
            z = np.stack(
                [
                    np.ones((48, 4)),
                    loss[c] - loss[a],
                    (a == 0) & (c != 0),
                    (a != 0) & (c == 0),
                    (a == 2) & (c != 2),
                    (a != 2) & (c == 2),
                    differences,
                ],
                -1,
            )
            for k in (0, 1):
                selected = conflict[b, j::4] == k
                result[i, k] += mass[b, h, j, t] * z[selected].sum((0, 1)) / 3072
    np.testing.assert_allclose(result, r["groups"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        (result[:, :, 2] - result[:, :, 3]).sum(-1),
        r["rates"][:, 2, 0, 0] - r["rates"][:, 3, 0, 0],
        rtol=0,
        atol=1e-12,
    )
    for i in (0, 1):
        u = v["sender"][i, 3]
        a = past[d.feed.MODELS[i] + "_axes"][..., 1]
        z = (
            0.5
            + np.outer(np.array([-1, 1]), [-3, -1, 1, 3])[:, :, None]
            * a[:, None, :]
            / 14
        )
        np.testing.assert_allclose(u, z, rtol=0, atol=1e-12)
    return result


def main():
    for n, mod in (
        (6012, experiment.plan.feed),
        (6015, experiment.plan),
        (6016, experiment),
    ):
        old.replay.compare(mod.DEST, d.PINS[n], mod.report()[1])
    v = d.io.load(experiment.plan.DEST, d.PINS[6015])
    r = d.io.load(experiment.DEST, d.PINS[6016])
    diagnostics = old.breakdown.measure(v, r)
    err = old.check(
        v,
        r,
        diagnostics,
        feed=experiment.plan.feed,
        number=6012,
        cases=experiment.CASES,
    )
    groups = contributions(v, r)
    print(
        "Verified",
        r["status"].size,
        "outcomes, errors avoided in conflict",
        groups[:, 1, 5].tolist(),
        "max error",
        err,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
