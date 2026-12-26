"""R5874. Execute only frozen checks and price predictions by independent tool blocks."""

import numpy as np
import rtm_identifier_metrics as stats
import rtm_identifier_trial as trial
import rtm_prefix_locks as locks
import rtm_prefix_plan as plan
from rtm_context_metrics import _sign_tail

io = plan.io
LOCK = locks.PINS.get(5873)
OBS = "cf15326c60a6dd219264d0ed40c031c579ed1935cbd2a510daae67d8ffbc10c8"
DEST = plan.data.file(5874, "score")


def aggregate(v, events, *, single_draws=True):
    masks = v["mask"]
    replies = events["reply"].reshape(*masks.shape[:-1], 2, 48)
    y = events["truth"]
    np.testing.assert_array_equal(y[0, 0], y[1, 1])
    np.testing.assert_array_equal(y[0, 1], y[1, 0])
    np.testing.assert_array_equal(y[:, 0], 1 - y[:, 1])
    rows = []
    for i, j in np.ndindex(masks.shape[:2]):
        p = v["prob"][i]
        mask = masks[i, j]
        s = stats.metrics(p, mask, replies[i, j], y)
        semantic = (p - y[:, 0]) ** 2
        before = 0.1875 + 0.25 * semantic
        after = np.where(mask, semantic + 0.04, before)
        np.testing.assert_allclose(s["post"], after.mean((1, 2)), atol=1e-12, rtol=0)
        np.testing.assert_allclose(s["before"], before.mean((1, 2)), atol=1e-12, rtol=0)
        rows.append(
            {
                "preRisk": s["before"],
                "postRisk": s["post"],
                "itemCost": s["cost"],
                "toolRaw": s["tool"],
                "requests": mask.sum(-1).mean(-1),
            }
        )
    raw = {
        k: np.stack([row[k] for row in rows]).reshape(
            *masks.shape[:2], *rows[0][k].shape
        )
        for k in rows[0]
    }
    if masks.shape[2] != (37 if single_draws else 4):
        raise ValueError("Unexpected comparison size")

    def squash(x):
        if not single_draws:
            return x
        return np.concatenate(
            [x[:, :, :5], x[:, :, 5:].mean(axis=2, keepdims=True)], axis=2
        )

    tool = squash(raw["toolRaw"])
    diff = tool - tool[:, :, :1]
    se = diff.std(axis=-1, ddof=1) / np.sqrt(12)
    delta = diff.mean(axis=-1)
    passes = (delta >= 0.005) & (delta - 2 * se > 0)
    signs = np.array([_sign_tail(x) for x in diff.reshape(-1, 12)]).reshape(delta.shape)
    return {
        **raw,
        "tool": tool,
        "mean": tool.mean(-1),
        "delta": delta,
        "se": se,
        "pass": passes,
        "sign": signs,
        "adopt": passes[:, 0, 1:].all(-1),
        "count": squash(raw["requests"]),
        "before": squash(raw["preRisk"]),
    }


def report():
    v = io.load(plan.DEST, LOCK)
    for i in range(2):
        np.testing.assert_array_equal(
            v["mask"][i, 0], plan.inspect.plan(v["prob"][i])["mask"]
        )
    np.testing.assert_array_equal(
        v["mask"][:, 1],
        np.broadcast_to(
            np.random.default_rng(586303).permutation(48) < 12, v["mask"][:, 1].shape
        ),
    )
    events = trial.execute(v["mask"].reshape(-1, 2, 48), source=plan.data, digest=OBS)
    raw = aggregate(v, events)
    return {
        "registration": plan.data.REG,
        "run": 5874,
        "models": plan.MODELS,
        "arms": plan.ARMS,
        "rules": plan.RULES,
        "tools": plan.data.native.NAMES,
        "plan": LOCK,
        "observations": OBS,
        "mean": raw["mean"].tolist(),
        "adopt": bool(raw["adopt"].all()),
        "axes": "mean, delta, se, pass by model,rule,method. delta = control minus attention. event method flattens model,rule,original method including individual single draws.",
    }, {**raw, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
