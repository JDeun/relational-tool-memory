"""Evaluate exact history and mapping probabilities without assuming observed test frequencies."""

import numpy as np
import rtm_identifier_metrics as stats
import rtm_identifier_strength_plan as frozen
import rtm_identifier_trial as trial
from rtm_context_metrics import _sign_tail

io = frozen.io
LOCK = "d8b9f5b07a0789b19ecc0f0ac5876564a98291669883f5f13465f4284cac6b8e"
DEST = frozen.data.file(5862, "score")
DIAG = ("always", "latest", "frequency", "ignore", "bayes", "gated")


def diagnostic(p0, pre, grid, q, y):
    # Only the pre-check response to evidence changes here.
    p = p0[0]
    h = np.stack(
        (np.zeros_like(q), grid[:, -1], grid.mean(1), np.full_like(q, 0.5), q), axis=1
    )
    u = h[:, :, None, None] + (1 - 2 * h[:, :, None, None]) * p
    u = np.concatenate((u, pre[:, 0:1]), axis=1)
    return (
        (1 - q[:, None, None, None]) * (u - y[:, 0]) ** 2
        + q[:, None, None, None] * (u - y[:, 1]) ** 2
    ).mean((-1, -2))


def score(plan, events):
    shape = plan["pre"].shape
    if shape[:3] != (2, 64, len(frozen.ARMS)) or shape[-2:] != (2, 48):
        raise ValueError("Unexpected shape")
    rep = events["reply"].reshape(*shape[:-1], 2, 48)
    y = events["truth"]
    mass, q = plan["mass"], plan["q"]
    rows = []
    for i, j in np.ndindex(2, 64):
        v = stats.metrics(
            plan["p0"][i],
            plan["mask"][i, j],
            rep[i, j],
            y,
            q=q[j],
            pre_override=plan["pre"][i, j],
        )
        rows.append({k: v[k] for k in ("post", "before", "cost", "tool")})
    raw = {
        k: np.stack([r[k] for r in rows]).reshape(2, 64, *rows[0][k].shape)
        for k in rows[0]
    }
    raw["historyRisk"] = np.stack(
        [
            diagnostic(plan["p0"][i], plan["pre"][i], plan["history"], q, y)
            for i in range(2)
        ]
    )

    def integrate(v):
        return np.einsum("h,mh...->m...", mass, v)

    tool = integrate(raw["tool"])
    mean = tool.mean(-1)
    np.testing.assert_allclose(mean, integrate(raw["post"]), rtol=0, atol=1e-12)
    paired = tool - tool[:, 0:1]
    se = paired.std(-1, ddof=1) / np.sqrt(12)
    delta = paired.mean(-1)
    passed = (delta >= 0.005) & (delta - 2 * se > 0)
    sign = np.array([[_sign_tail(v) for v in a] for a in paired])
    diag = integrate(raw["historyRisk"])
    before = integrate(raw["before"])
    np.testing.assert_allclose(before[:, 0], diag[:, -1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(before[:, 1], diag[:, -2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(diag[:, 3], 0.25, atol=1e-12, rtol=0)
    linear = (1 - 2 * q[None, :, None]) * plan["base"][:, None]
    return {
        **raw,
        "mean": mean,
        "meanBefore": before,
        "diag": diag,
        "delta": delta,
        "se": se,
        "passes": passed,
        "adopt": passed[:, 1:].all(-1),
        "sign": sign,
        "integratedTool": tool,
        "checksPerPanel": integrate(plan["mask"].sum(-1).mean(-1)),
        "logitGap": integrate(abs(linear - plan["internal"]).mean(-1)),
        "probGap": integrate(
            abs(plan["pre"][:, :, 0] - plan["pre"][:, :, 2]).mean((-1, -2))
        ),
    }


def report():
    p = io.load(frozen.DEST, LOCK)
    events = trial.execute(p["mask"].reshape(-1, 2, 48))
    v = score(p, events)
    return {
        "registration": frozen.REG,
        "run": 5862,
        "plan": LOCK,
        "arms": frozen.ARMS,
        "models": frozen.first.MODELS,
        "diagnostics": DIAG,
        "adopt": bool(v["adopt"].all()),
        "costs": v["mean"].tolist(),
        "diagnosticBefore": v["diag"].tolist(),
        "axes": "mean,meanBefore = model,arm. post,before,tool,cost include history after model. method in calls flattens model,history,arm. diag is pre-check risk.",
    }, {**v, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
