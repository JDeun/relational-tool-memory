"""R6280. Precommitted comparisons of confidence, operation choice and tools."""

import numpy as np
import rtm_repair_stream_score as score

policy = score.policy
data = score.data
io = data.io
PINS = policy.PINS
DEST = data.file(6280, "detail")


def metrics(family, phrase, choice, success, forecasts, law):
    world = success.mean((3, 4))
    pooled = world.mean(-1)
    tools = np.stack(
        [success[:, :, :, family == f].mean((3, 4, 5)) for f in range(3, 6)], -1
    )
    style = np.stack(
        [success[:, :, :, sub].mean((3, 4, 5)) for sub in (phrase < 4, phrase >= 4)], -1
    )
    disagreement = choice[:, :, 0] != choice[:, :, 5]
    differ = np.einsum("msnlh,wh->msw", disagreement, law.sum(2)) / (
        choice.shape[3] * choice.shape[4]
    )
    # Forecast loss for the observed seventh winner, not the latent state.
    risk = forecasts**2 @ law[:, :, 0].T + (1 - forecasts) ** 2 @ law[:, :, 1].T
    brier = risk.mean(-1)
    gains = world[:, :, 0] - world[:, :, 8]
    vs_off = pooled[:, :, 0] - pooled[:, :, 4]
    matched = pooled[:, :, 0] - pooled[:, :, 5]
    check = np.stack(
        [
            vs_off >= 0.03 - 1e-12,
            gains.mean(-1) >= 0.002 - 1e-12,
            gains[..., 2] >= 0.01 - 1e-12,
            gains[..., 0] >= -0.015 - 1e-12,
            np.broadcast_to(brier[:, 0] < brier[:, 3], vs_off.shape),
            matched >= -0.005 - 1e-12,
        ],
        -1,
    )
    lead = pooled[:, :, 0] - pooled[:, :, 5:].max(-1)
    loss = tools[:, :, 5:].max(2) - tools[:, :, 0]
    passed = check.all(-1)
    distinct = passed & (lead >= 0.01 - 1e-12) & (loss.max(-1) <= 0.02 + 1e-12)
    # Perfect topic, but the seventh outcome is unobservable. Only when
    # the two links disagree does uncertainty in that outcome matter.
    ceiling = 0.5 + 0.375 * (1 + law.max(-1).sum(-1)) / 2
    return {
        "world": world,
        "pooled": pooled,
        "tools": tools,
        "style": style,
        "differ": differ,
        "risk": risk,
        "brier": brier,
        "gains": gains,
        "checks": check,
        "lead": lead,
        "toolLoss": loss,
        "passed": passed,
        "distinct": distinct,
        "ceiling": ceiling,
    }


def report():
    a = io.load(data.DEST, PINS[6271])
    b = io.load(policy.train.DEST, PINS[6274])
    p = io.load(policy.DEST, PINS[6277])
    y = io.load(score.DEST, PINS[6279])
    return {
        "run": 6280,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6271, 6274, 6277, 6279)],
        "models": policy.old.NAMES,
        "arms": policy.ARMS,
        "forecasts": policy.train.METHODS,
        "worlds": score.WORLDS,
        "layout": "Success by model, seed, method and optional world, tool or language. Brier by seed and forecaster. Checks compare off, count overall, single reversal, stable, Brier and same GRU direct. Integrity required separately.",
    }, metrics(
        a["family"][p["held"]],
        y["phrase"],
        p["choice"],
        y["success"],
        b["probability"],
        y["law"],
    )


if __name__ == "__main__":
    io.save(DEST, *report())
