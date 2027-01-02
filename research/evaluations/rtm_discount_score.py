"""R5913. Apply only the frozen decisions to archived targets and conditional reports."""

import numpy as np
import rtm_discount_plan as plan
import rtm_noisy_score as old

io = plan.io
pins = plan.PINS
DEST = plan.prior.base.data.prior.file(5913, "discount-score")


def losses(v, initial):
    _, weights = plan.prior.settings()
    pred = v["prediction"]
    mask = v["mask"]
    if mask.shape != (4, 9, 3, 2, 2, 2, 48) or (mask & ~v["original"]).any():
        raise ValueError("Unexpected report budget")
    if pred.shape != (2, *mask.shape) or not ((pred >= 0) & (pred <= 1)).all():
        raise ValueError("Invalid predictions")
    np.testing.assert_array_equal(
        initial["reply"],
        np.where(v["original"][..., None, :], np.arange(2)[:, None], 2),
    )
    costs = plan.prior.PRICE * mask
    out = []
    for e in plan.prior.GRID:
        item = costs.copy()
        for flip, prob in enumerate((0.75, 0.25)):
            target = initial["truth"][:, None, None, :, flip, :]
            clean = initial["reply"][..., flip, :]
            a = np.where(mask, clean, 0)
            reported = np.where(a == 0, e, 1 - e)
            item += prob * (
                (1 - reported) * (pred[0] - target) ** 2
                + reported * (pred[1] - target) ** 2
            )
        out.append(item.reshape(4, 9, 3, 2, 2, 2, 12, 4).mean((5, 7)))
    tool = np.einsum("shj,jph...->sp...", weights, np.stack(out))
    for here, there in ((0, 2), (2, 4)):
        np.testing.assert_allclose(
            tool[:, here], initial["tool"][:, there], atol=1e-12, rtol=0
        )
    raw = tool[..., 0, :].transpose(0, 1, 3, 2, 4).reshape(2, 4, 2, 36)
    direct = raw.mean(-1)
    excess = direct - direct[[0, 1], [2, 0]][:, None]
    d = raw[:, :3] - raw[:, 3:]
    delta = d.mean(-1)
    se = d.std(-1, ddof=1) / 6.0
    count = np.einsum("shj,ph...->sp...", weights, mask.sum(-1).mean(-1))
    return {
        "tool": tool,
        "direct": direct,
        "excess": excess,
        "worst": excess.max(0),
        "count": count,
        "delta": delta,
        "se": se,
        "passes": (delta >= 0.005) & (delta > 2 * se),
    }


def report():
    v = io.load(plan.DEST, pins[5912])
    initial = io.load(old.DEST, pins[5910])
    raw = losses(v, initial)
    return {
        "run": 5913,
        "registration": plan.REG,
        "plan": pins[5912],
        "source": pins[5910],
        "policies": plan.POLICY,
        "candidate": bool(raw["passes"].all()),
        "axes": "tool=stable or independent,policy,suite,model,arm,tool. direct and excess=regime,policy,model. worst=policy,model. delta is control minus minimax.",
    }, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
