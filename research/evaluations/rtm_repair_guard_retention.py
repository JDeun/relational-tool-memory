"""R6654. Separate net accuracy from preservation by original margin magnitude."""

import numpy as np
import rtm_repair_guard_residual as audit

score = audit.score
policy = score.policy
data = score.data
PINS = data.PINS
io = data.io
DEST = data.file(6654, "retention")
HEADS = (0, 1, 35, 36, 37, 38)
METRICS = ("base", "right", "lost", "gained", "activated", "vulnerable")


def report():
    v = io.load(policy.DEST, PINS[6647])["choice"]
    ids = io.load(policy.prior.replica.trust.DEST, PINS[6591])["ticket"][
        list(policy.prior.CONDITIONS)
    ]
    active = io.load(score.old.gate.DEST, PINS[6622])["active"]
    target = (
        1 - 2 * io.load(score.prior.previous.DEST, PINS[6598])["literalGold"][:, 0][ids]
    )
    u = io.load(score.DEST, PINS[6648])
    rates = np.empty((2, 2, len(HEADS), 4, 2, 2, len(METRICS)))
    ranks = []
    for j, name in enumerate(data.MODELS):
        base = io.load(data.file(6645 + j, "apply-" + name), PINS[6645 + j])[
            "literal_base"
        ]
        rank = np.argsort(np.argsort(abs(base), kind="stable"))
        ranks.append(rank)
        small = rank[ids] < 24
        np.testing.assert_array_equal(small.sum((-1, -2)), np.full((4, 2), 5760))
        before = np.sign(base[ids]) == target
        use = active[j, 0, ids + 48]
        for s, h in np.ndindex(2, len(HEADS)):
            right = np.where(use, v[j, s, 1, HEADS[h]] == target, before)
            metrics = (
                before,
                right,
                before & ~right,
                ~before & right,
                use,
                use & before,
            )
            for b, mask in enumerate((small, ~small)):
                rates[j, s, h, :, :, b] = np.stack(
                    [(metric & mask).sum((-1, -2)) / 5760 for metric in metrics], -1
                )
    for idx, key in enumerate(("literal", "loss", "gain"), 1):
        np.testing.assert_allclose(
            rates[..., idx].mean(-1),
            np.take(u[key][:, :, 0], HEADS, axis=2).mean(-1),
            rtol=0,
            atol=1e-12,
        )
    vulnerable = rates[..., 5]
    conditional = np.divide(
        rates[..., 2], vulnerable, out=np.zeros_like(vulnerable), where=vulnerable > 0
    )
    return {
        "run": 6654,
        "registration": audit.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6591, 6598, 6622, 6645, 6646, 6647, 6648)],
        "heads": [policy.HEADS[k] for k in HEADS],
        "metrics": METRICS,
        "layout": "Literal rates per model, seed, selected reader, condition, population, low or high half of absolute pre-write margin, and metric. Conditional loss divides lost by initially correct and activated. Defined flag indicates a nonzero denominator.",
    }, {
        "rank": np.stack(ranks),
        "rates": rates,
        "conditional": conditional,
        "defined": vulnerable > 0,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
