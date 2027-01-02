"""R6197. Recompute the twelve-purchase initial summary over 128 requests."""

import numpy as np
import rtm_repair_switch_online as online

plan = online.plan
io = plan.io
PINS = plan.PINS
prior = plan.prior
DEST = plan.data.file(6197, "switch-fixed")


def fixed(pre, a, s, b, t):
    world = a["schedule"]
    if not (world[:, :12] == world[:, :1]).all():
        raise ValueError("Direction change during initialization")
    w = s[pre + "_weight"] / 3
    choice = a[pre + "_action"][:, :, 0]
    mass = np.stack([t[pre + str(r) + "mass12"][:, :, 0] for r in (0, 1)])
    suffix = []
    for r in (0, 1):
        fail, obs = online.kernel.receipts(pre, b, w[:, ::-1] if r else w)
        risk = np.stack([fail, obs[0, :, None] * [0, 0, 1]], -1)
        suffix.append(prior.apply(choice, risk))
    suffix = np.stack(suffix)
    prefix = np.array([0.1, 1.0])
    rows = []
    for path in world:
        start = path[0]
        weight = mass[start]
        stats = np.einsum("abk,rabkm->rabm", weight, suffix)[path]
        stats[:12] = prefix
        orientation = np.broadcast_to(weight @ a["grid"], stats.shape[:-1]).copy()
        prob = t[pre + str(start) + "match"][:, :, 0]
        # During initialization use the same agreement model and all prior paid reports.
        counts = np.ones((*weight.shape[:-1], 1))
        for step in range(12):
            post = np.array(
                [float(prior.policy.posterior(step, j)) for j in range(step + 1)]
            )
            orientation[step] = counts @ post
            pad = ((0, 0), (0, 0), (0, 1))
            counts = np.pad(counts * (1 - prob[..., None]), pad) + np.pad(
                counts * prob[..., None], (*pad[:2], (1, 0))
            )
        np.testing.assert_allclose(counts, weight, atol=1e-12, rtol=0)
        result = online.pack(
            stats.reshape(128, 4, 2), orientation.reshape(128, 4), path
        )
        rows.append(result.reshape(128, 2, 2, 1, 4))
    return np.stack(rows)


def report():
    a, s, b = online.kernel.prepare()
    t = io.load(prior.DEST, PINS[6181])
    prev = io.load(plan.source.DEST, PINS[6189])
    out = {}
    for h, pre in enumerate(plan.COHORTS):
        y = fixed(pre, a, s, b, t)
        np.testing.assert_allclose(
            y[:2, :64, ..., 0, :3].mean(1),
            prev["primary"][h, ..., 0, :],
            rtol=0,
            atol=1e-12,
        )
        out[pre + "_metrics"] = y
    return {
        "run": 6197,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6193, 6175, 6180, 6181, 6189)],
        "metrics": online.METRICS,
        "layout": "Fixed twelve-probe prefix using the original joint predictions. First 64 steps of stable cases must match R6189. Same per-time axes as R6195 with one arm.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
