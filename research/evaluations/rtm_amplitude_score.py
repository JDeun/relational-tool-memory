"""R5919. Compare fourfold writes and the frozen trust policy."""

import numpy as np
import rtm_amplitude_plan as plan
import rtm_direction_score as previous

io = plan.io
pins = plan.pins
DEST = plan.base.data.prior.file(5919, "amplitude-score")


def validate(v):
    if (
        v["prob"].shape != (2, 9, 2, 48)
        or v["mask"].shape != (2, 2, 9, 2, 48)
        or v["mask"].dtype != bool
    ):
        raise ValueError("Expected two backbones, nine predictors and two policies")
    common = np.random.default_rng(586303).permutation(48) < 12
    np.testing.assert_array_equal(
        v["mask"][:, 1], np.broadcast_to(common, v["prob"].shape)
    )
    np.testing.assert_array_equal(
        v["mask"][:, 0], plan.p.inspect.plan(v["prob"])["mask"]
    )
    np.testing.assert_allclose(
        v["prob"][:, :, 0], 1 - v["prob"][:, :, 1], rtol=0, atol=1e-15
    )


def aggregate(v, events):
    validate(v)
    mask = v["mask"]
    reply = events["reply"].reshape(*mask.shape[:-1], 2, 48)
    truth = events["truth"]
    np.testing.assert_array_equal(truth[0], 1 - truth[1])
    np.testing.assert_array_equal(truth[:, 0], 1 - truth[:, 1])
    rows = []
    for i, j in np.ndindex(2, 2):
        prob = v["prob"][i]
        m = mask[i, j]
        part = previous.metrics.metrics(prob, m, reply[i, j], truth)
        errors = (prob - truth[:, 0]) ** 2
        cost = np.where(m, errors + 0.04, 0.1875 + 0.25 * errors)
        np.testing.assert_allclose(
            part["tool"], cost.reshape(9, 2, 12, 4).mean((1, 3)), atol=1e-12, rtol=0
        )
        rows.append(part)
    raw = {
        k: np.stack([r[k] for r in rows]).reshape(2, 2, *rows[0][k].shape)
        for k in ("before", "post", "delta", "se", "sign", "passes", "tool")
    }
    raw["qualified"] = raw["passes"][:, 0, 1:].all(-1)
    raw["count"] = mask.sum(-1)
    sign = truth[0, 0].astype(float) * 2 - 1
    for k, values in (
        ("score", v["score"][:, :, 64:]),
        ("prob", v["prob"][:, :, 0] - 0.5),
    ):
        correct = values * sign
        raw[k + "Hits"] = previous.signal.align(values, sign)
        raw[k + "Shift"] = np.abs(values - values[:, 5:6]).mean(-1)
        raw[k + "Corrected"] = ((correct[:, 5:6] < 0) & (correct > 0)).sum(-1)
        raw[k + "Damaged"] = ((correct[:, 5:6] > 0) & (correct < 0)).sum(-1)
    raw["gateCount"] = np.stack(
        [np.bincount(g.sum(-1), minlength=3) for g in v["gate"][:, 64:]]
    )
    return raw


def report():
    v = io.load(plan.DEST, pins[5918])
    validate(v)
    events = previous.trial.execute(
        v["mask"].reshape(-1, 2, 48), source=plan.base.data, digest=plan.base.OBS
    )
    raw = aggregate(v, events)
    ref = io.load(previous.DEST, pins[5907])
    for k in ("truth", "targets"):
        np.testing.assert_array_equal(events[k], ref[k])
    np.testing.assert_array_equal(
        raw["tool"][:, :, [4, 5, 6, 8]], ref["tool"][:, :, [0, 1, 7, 4]]
    )
    return {
        "registration": plan.gate.REG,
        "run": 5919,
        "plan": pins[5918],
        "models": plan.p.MODELS,
        "arms": plan.ARMS,
        "rules": plan.p.RULES,
        "candidate": bool(raw["qualified"].all()),
        "axes": "post model,inspection,arm. gateCount model,0/1/2 displays written. Corrected,Damaged,Shift relative to direct index 5.",
    }, {**raw, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
