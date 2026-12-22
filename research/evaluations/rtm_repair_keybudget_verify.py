"""R7410. Check the matched-budget contrast against raw captures and item counts."""

import numpy as np
import rtm_repair_keybudget_score as s
from rtm_repair_keybudget_check import rebuild
from rtm_repair_keycluster_verify import count
from rtm_repair_reproduce import compare

io, p, PINS = s.io, s.p, s.PINS
DEST = p.file(7410, "verify")


def reference(v, passed, risk):
    x = v.reshape(2, 32, 2, 2, 2, 2, 6)
    target = np.where(np.eye(2, dtype=bool), 1, -1)[None, None, None, :, None, :, None]
    credit = np.where(x == 0, 1, 2 * (x == target))
    points = credit.sum((2, 3, 4, 5))
    by_lang = credit.sum((1, 3, 4, 5)) / 512
    by_show = credit.sum((1, 2, 3, 5)) / 512
    diff = np.stack([points[..., 0] - points[..., i] for i in range(1, 6)], -1)
    n = np.array([[count(row) for row in model.T] for model in diff])
    prob = n / (2**32)
    adj = (
        np.array(
            [max(t * (prob >= t).sum() for t in prob.flat if t <= j) for j in prob.flat]
        )
        .reshape(2, 5)
        .clip(max=1)
    )
    gap = diff.sum(1) / 1024
    robust = np.stack([np.delete(diff, i, 1).mean(1) for i in range(32)]).min(0) > 0
    valid = (
        (gap >= [0.05, 0.01, 0.01, 0.01, 0.01])
        & robust
        & passed[:, None]
        & (adj <= 0.05)
    )
    for acc in (by_lang, by_show):
        valid[:, 0] &= (acc[..., 0] > acc[..., 1]).all(1)
    a, b, e = p.base.guard.environments().T
    base = a + (1 - a - b) * (1 - e)
    guarded = base + risk * (1 - e - base)
    prob = np.column_stack([base, guarded])[None, :, :, None, None]
    correct = by_lang[:, None, None]
    end = prob * correct + (1 - prob) * (1 - correct)
    return {
        "points": points,
        "language": by_lang,
        "display": by_show,
        "gaps": gap,
        "exceed": n,
        "adjusted": adj,
        "valid": valid,
        "internal": valid.all(1),
        "end": end,
    }


def report():
    raw, z = p.inputs()
    policy = io.load(p.DEST, PINS[7408])
    for j, r in enumerate(raw):
        np.testing.assert_array_equal(
            rebuild(r["logits"], z["selected"][j], z["votes"][j]), policy["votes"][j]
        )
        t = r["tokens"].reshape(160, 2)[32:]
        for col in t.T:
            np.testing.assert_array_equal(2 * col, policy["tokens"][j])
    risk = io.load(p.base.guard.file(7385, "score"), PINS[7385])["risk"][:, 1]
    y = reference(policy["votes"], z["passed"], risk)
    compare(io.load(s.DEST, PINS[7409]), y)
    old = io.load(p.src.file(7403, "score"), PINS[7403])
    np.testing.assert_array_equal(
        y["points"][..., [1, 4, 5]] / 32, old["clean"].mean(2)[..., [3, 2, 1]]
    )
    return {
        "run": 7410,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7385, 7400, 7401, 7402, 7403, 7408, 7409)],
        "layout": "Check canonical raw votes, exactly matched input tokens per pair, old control scores, split enumeration and channel mixture.",
    }, {k: y[k] for k in ("adjusted", "valid", "internal")}


if __name__ == "__main__":
    io.save(DEST, *report())
