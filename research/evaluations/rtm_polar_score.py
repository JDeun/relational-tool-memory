"""R6003. Execute paired decisions and measure the change within 48 situations."""

import numpy as np
import rtm_polar_audit as audit
import rtm_polar_plan as plan
import rtm_target_score as task

d = plan.d
DEST = d.file(6003, "polar-score")
CONTROLS = (1, 2, 6)


def summary(v, r):
    a = np.take(v["axes"], np.argsort(plan.base.mix()), axis=4)
    canonical = a[:, :, :, :, ::4, 1]
    event = canonical.swapaxes(2, 3).reshape(2, 2, 3, 48)
    stats = audit.check(event)
    pair = r["pair"]
    # shape model, style, field, arm, world, situation
    combined = pair.mean(1).transpose(0, 2, 3, 1, 4).reshape(2, 9, 3, 48)
    gap = combined - combined[:, :1]
    delta = gap.mean(-1)
    se = gap.std(-1, ddof=1) / np.sqrt(48)
    rates = r["freq"].mean((1, 2, 5))
    valid = (
        (delta[:, :, 0] >= 0.005)
        & (delta[:, :, 0] > 2 * se[:, :, 0])
        & (rates[:, :, 0, 2] + 1e-12 >= rates[:, :1, 0, 2])
        & (delta[:, :, 1:] >= -0.005 - 1e-12).all(-1)
    )
    return {
        **stats,
        "event": event,
        "styleCost": pair.mean((2, 5)),
        "fieldCost": pair.mean(-1),
        "cost": combined.mean(-1),
        "rates": rates,
        "delta": delta,
        "se": se,
        "keep": valid[:, CONTROLS].all(-1),
    }


def report():
    v = d.io.load(plan.DEST, d.PINS[6002])
    for k, z in plan.report()[1].items():
        np.testing.assert_array_equal(z, v[k])
    rows = [
        task.trial({k: v[k][:, j] for k in ("decisions", "agree", "axes")}, b)
        for j, b in np.ndindex(2, 2)
    ]
    r = {
        k: np.stack([x[k] for x in rows], 1).reshape(2, 2, 2, *rows[0][k].shape[1:])
        for k in rows[0]
    }
    z = summary(v, r)
    return {
        "run": 6003,
        "registration": plan.text.REG,
        "source": d.PINS[6002],
        "arms": plan.ARMS,
        "models": d.feed.MODELS,
        "controls": CONTROLS,
        "axes": "Raw outcomes: model, style, field, R5997 trailing axes. Paired errors use 48 situations. Hits use first ordering for each situation. Cost and rates average both styles.",
        "candidate": bool(z["keep"].all()),
        "prediction": bool(z["confirmed"].all()),
    }, {**r, **z}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
