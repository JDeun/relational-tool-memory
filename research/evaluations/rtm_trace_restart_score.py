"""R6057. Paired changes in sharing after exactly eight uninformative groups."""

import numpy as np
import rtm_trace_restart_plan as plan

feed = plan.feed
io = plan.io
PINS = plan.PINS
DEST = feed.data.data.file(6057, "restart-score")


def calculate(c, r):
    if c.shape != (2, 9, 2, 512, 8) or c.dtype != np.bool_:
        raise ValueError("Wrong choice shape")
    if np.any(c[:, :, 0, :, 0] != c[:, :, 1, :, 0]):
        raise ValueError("Response before first different observation")
    if np.min(np.isin(r["high"], [1, 2]).sum(-1)) < 80:
        raise ValueError("High inspection budget slack")
    rejected = np.where(c, r["reject"][:, :, 16:, 1], r["reject"][:, :, 16:, 0])
    loss = rejected + 0.65 * c
    pair = c[:, :, 1].astype(float) - c[:, :, 0]
    contrast = pair.mean(-1)
    delta = contrast.mean(-1)
    se = contrast.std(-1, ddof=1) / np.sqrt(512)
    late = pair[..., 6:].mean((-1, -2))
    strong = r["strong"]
    split = np.stack(
        [c[:, :, 1][:, :, mask].mean(-1) for mask in (strong, ~strong)], -1
    )
    if not np.all(strong.sum(1) == 4):
        raise ValueError("Unbalanced terminal groups")
    passed = (delta[:, 0] >= 0.20) & (delta[:, 0] > 2 * se[:, 0])
    forecast = (delta[:, 0] > delta[:, 3]) & (delta[:, 0] < 0.20)
    return {
        "loss": loss,
        "cost": loss.mean((-1, -2)),
        "share": c.mean((-1, -2)),
        "split": split,
        "contrast": contrast,
        "delta": delta,
        "se": se,
        "late": late,
        "time": pair.mean(-2),
        "pass": passed,
        "forecast": forecast,
    }


def report():
    v = io.load(plan.DEST, PINS[6056])
    for k, val in plan.report()[1].items():
        np.testing.assert_array_equal(val, v[k])
    records = io.load(feed.data.DEST, PINS[6039])
    for k, val in feed.data.tools.table().items():
        np.testing.assert_array_equal(val, records[k])
    r = feed.paired(records)
    z = calculate(v["choice"], r)
    return {
        "run": 6057,
        "registration": feed.REG,
        "sources": [PINS[6039], PINS[6056]],
        "arms": plan.ARMS,
        "both": bool(z["pass"].all()),
        "layout": "Loss: per last group rejections and displaced high-cost service, by model/arm/loss or return/stream/group. Contrast: paired 8-group difference. Split: return high/weak. Time: 17..24.",
    }, {**r, **z}


if __name__ == "__main__":
    io.save(DEST, *report())
