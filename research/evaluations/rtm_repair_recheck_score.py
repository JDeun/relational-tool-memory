"""R6505. Reread one original under sign damage and a shared query budget."""

import numpy as np
import rtm_repair_directive_outcome as core
import rtm_repair_recheck_policy as policy

io = policy.io
PINS = policy.PINS
DEST = policy.match.file(6505, "score")
ERROR = np.array([0.0, 0.1, 0.4])
METRICS = ("action", "lost", "actionChecks", "reportChecks")


def contracts(gate, off, target, cond):
    truth = (1.0 - 2.0 * target.astype(float))[:, None, None, None]
    edge = np.where(truth == 1, cond[None, ..., 0], -cond[None, ..., 1])
    return gate[:, :, None, None, None], off[:, :, None, None, None], truth, edge


def estimates(choice, parts, inspect, errors=ERROR):
    # Signs are balanced within draws. Damage changes the presented sign only.
    gate, off, truth, edge = parts
    n = choice.shape[0] * choice.shape[-2] * choice.shape[-1]

    def metric(head):
        reward = 0.61375 + 0.21375 * edge * np.where(gate[0], head, off[0])
        lost = np.maximum(0, 0.5 * truth * (off[1] - head)) * gate[1]
        return np.stack([reward, lost])

    clean = metric(choice)
    result = clean.mean(axis=(1, 3, 4)).T
    slope = np.zeros((len(inspect), choice.shape[1], 2))
    fee = np.zeros_like(slope)
    for i, flip in enumerate(policy.FLIPS):
        # P(undetected) depends on observed sign AFTER damage.
        ix = np.arange(4) ^ flip
        damage = metric(choice[..., ix]) - clean
        missed = 1.0 - inspect[..., ix, i]
        slope += 0.5 * np.einsum("ktgdv,ctgdv->kgc", missed, damage, optimize=False) / n
        # Averaging over four equiprobable signs is invariant to both flips.
        fee += (
            np.einsum(
                "ktgdv,ct->kgc",
                inspect[..., i],
                gate[:, :, 0, 0, 0].astype(float),
                optimize=False,
            )
            / n
        )
    values = result + errors[:, None, None, None] * slope
    return np.concatenate([values, np.broadcast_to(fee, values.shape)], -1)


def sweep(sign, gate, off, topic, cond, inspect):
    parts = contracts(gate, off, topic, cond)
    return np.stack(
        [np.stack([estimates(h, parts, inspect) for h in seed], 2) for seed in sign], 2
    )


def verdict(z):
    # model, damage, method, seed, reader, group, metric
    score = z[:, :, :, :, :, :, 0]
    primary = z[:, 2, 0, :, 0]
    delta = primary - z[:, 2, 1, :, 0]
    ext = score[:, :, :, :, core.old.old.policy.EXT].max(4)
    fixed = score[:, :, :, :, core.old.old.policy.MATCH].max(4)
    margins = score[:, :, :, :, 0, :, None] - np.stack(
        [np.full_like(ext, 0.61375), ext, fixed], -1
    )
    return {
        "advantage": delta,
        "check": np.stack(
            [delta[..., 0] >= 0.001 - 1e-12, delta[..., 1] <= 0.001 + 1e-12], -1
        ),
        "margins": margins,
        "unique": (margins >= np.array([0.03, 0.01, 0.01]) - 1e-12).all(-1),
    }


def report():
    k, u, sign, c = core.inputs()
    inspect = io.load(policy.DEST, PINS[6504])["inspect"]
    prev = io.load(core.DEST, PINS[6499])
    z = np.stack(
        [
            sweep(sign[m], k["gate"][m, 0], k["off"][m], u["topic"], c, inspect[m])
            for m in range(2)
        ]
    )
    base = prev["values"][:, 0][..., [0, 3]]
    np.testing.assert_allclose(
        z[:, 0, ..., :2],
        np.broadcast_to(base[:, None], z[:, 0, ..., :2].shape),
        rtol=0,
        atol=1e-12,
    )
    cost = z[..., 2:].mean(-1)
    np.testing.assert_allclose(
        cost[:, :, 1:3], np.repeat(cost[:, :, :1], 2, axis=2), rtol=0, atol=1e-12
    )
    return {
        "run": 6505,
        "registration": policy.match.REG,
        "freeze": core.score.FREEZE,
        "sources": [PINS[n] for n in (6441, 6462, 6466, 6469, 6470, 6498, 6499, 6504)],
        "errors": ERROR.tolist(),
        "rules": policy.RULES,
        "metrics": METRICS,
        "layout": "By model, total damage probability, source rule, seed, reader, population and metric. A read checks the presented index against an intact record, never the latent target. Cost matched across both purposes in expectation.",
    }, {"values": z, **verdict(z)}


if __name__ == "__main__":
    io.save(DEST, *report())
