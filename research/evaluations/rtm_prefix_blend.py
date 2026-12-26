"""R5876. Compare internal writing with external reuse of the same signed attention."""

import numpy as np
import rtm_prefix_locks as locks
import rtm_prefix_plan as plan

REG = "00d90892d9303235a89bb628d8dc8a979f324705"
LOCK = locks.PINS.get(5873)
DEST = plan.data.file(5876, "blend-plan")
io = plan.io
ARMS = ("attention", "direct", "external", "logitMix")
BETA = np.array([0.0, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0])
DEV = 64


def read_margin(raw):
    lengths = raw["lengths"]
    counts = raw["counts"][:, 0]
    x = raw["margins"].astype(float)
    if (
        lengths.shape != (224,)
        or counts.shape != (224,)
        or (counts < 2).any()
        or (counts >= lengths).any()
        or lengths.sum() != len(x)
        or not np.isfinite(x).all()
        or (abs(x) > 1).any()
    ):
        raise ValueError("Noncausal or malformed attention")
    result = []
    for row, active in zip(np.split(x, lengths.cumsum()[:-1]), counts, strict=True):
        if row[active:].any():
            raise ValueError("Attention continued into alternatives")
        result.append(row[:active].mean())
    pairs = plan.pred.ridge.grouped(np.array(result), plan.data.old.orders()[1])
    return plan.pred.cal.balanced(pairs)


def fit(base, signal):
    """Equalize development RMS only. Tied minima prefer earlier coefficients."""
    if (
        base.shape != (112,)
        or signal.shape != base.shape
        or not np.isfinite([base, signal]).all()
    ):
        raise ValueError("Expected one scalar for each question")
    rms = np.sqrt(np.square([base[:DEV], signal[:DEV]]).mean(1))
    ratio = rms[0] / rms[1] if rms[1] else 0.0
    choices = base[None, :] + BETA[:, None] * ratio * signal[None, :]
    trials = [
        plan.pred.cal.calibrate(np.stack([z, -z], 1), plan.pred.Y)
        for z in choices[:, :DEV]
    ]
    errors = np.stack([v[1] for v in trials])
    k = int(errors.min(axis=1).argmin())
    z = choices[k]
    scale = trials[k][0]
    p = plan.pred.cal.sigmoid(scale * z[DEV:])
    return {
        "score": z,
        "prob": np.stack([p, 1 - p]),
        "rms": rms,
        "ratio": ratio,
        "scale": scale,
        "beta": BETA[k],
        "loss": errors,
    }


def prepare(initial, margin):
    on, base = initial["score"][:2]
    added = [fit(base, s) for s in (margin, on - base)]
    raw = {k: np.stack([v[k] for v in added]) for k in added[0]}
    for k in ("score", "prob", "scale"):
        raw[k] = np.concatenate([initial[k][:2], raw[k]])
    raw["margin"] = margin
    draws = plan.inspect.plan(raw["prob"])
    np.testing.assert_array_equal(draws["mask"][:2], initial["mask"][0, :2])
    np.testing.assert_array_equal(draws["mask"][:, 0], draws["mask"][:, 1])
    raw.update(draws)
    raw["mask"] = np.stack([raw["mask"], initial["mask"][1, :4]])
    return raw


def report():
    primary = io.load(plan.DEST, LOCK)
    rows = []
    for i in range(2):
        _, a = plan.load(i)
        init = {k: v[i] for k, v in primary.items()}
        rows.append(prepare(init, read_margin(a)))
    return {
        "run": 5876,
        "registration": REG,
        "source": LOCK,
        "models": plan.MODELS,
        "arms": ARMS,
        "rules": plan.RULES,
        "grid": BETA.tolist(),
        "axes": "score, scale, prob and mask retain all four methods. rms, ratio, beta, loss refer to external and logitMix only. margin is the signed attention averaged over active tokens then differenced over orientations.",
    }, {k: np.stack([v[k] for v in rows]) for k in rows[0]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
