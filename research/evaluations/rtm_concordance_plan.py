"""R5926. Freeze role-conditional forecasts and purchase schedules on disjoint tools."""

import numpy as np
import rtm_concordance_observe as initial
import rtm_concordance_policy as policy

data = initial.data
p = data.base.primary
pins = data.pins
io = data.io
DEST = data.prior.file(5926, "concordance-plan")
ARMS = (
    "internal",
    "direct",
    "externalResidual",
    "externalStep",
    "externalMix",
    "neutral",
    "semanticHybrid",
)
SCALES = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])


def read(i, x):
    import rtm_concordance_audit as audit

    name = p.MODELS[i]
    n = 5923 + i
    path = data.prior.file(n, "attention-" + name)
    v = io.load(path, pins[n])
    m = data.base.audit.manifest(path, pins[n])
    prev = data.base.audit.manifest(
        data.prior.file(5904 + i, "attention-" + name), pins[5904 + i]
    )
    for k in (
        "name",
        "labels",
        "revision",
        "depth",
        "blockIndex",
        "keyBytes",
        "directionBytes",
        "ordinary",
        "scale",
        "restored",
    ):
        if m[k] != prev[k]:
            raise ValueError("Changed frozen setup: " + k)
    if (
        m["run"] != n
        or m["registration"] != data.REG
        or m["source"] != pins[5922]
        or m["write"] != "role-dependent final position"
        or not 0 < m["fitSeconds"] < m["seconds"]
        or not m["audited"]
    ):
        raise ValueError("Unregistered branch")
    check = audit.verify(name, x, v, m)
    keys = p.pred.ridge.grouped(v["links"], data.order())
    np.testing.assert_array_equal(keys[:, 0], keys[:, 1, ::-1])
    np.testing.assert_array_equal(np.unique(keys), np.arange(56))
    return v, check


def calibrate(scores):
    if scores.shape != (len(ARMS), 2, 112) or not np.isfinite(scores).all():
        raise ValueError("Two finite roles per method")
    labels = np.stack([p.pred.Y, ~p.pred.Y])
    prob = p.pred.cal.sigmoid(scores[:, None, :, :64] * SCALES[None, :, None, None])
    errors = np.square(prob - labels).mean(axis=(-1, -2))
    scale = SCALES[errors.argmin(1)]
    held = p.pred.cal.sigmoid(scores[:, :, 64:] * scale[:, None, None])
    return {"score": scores, "dev": errors, "scale": scale, "prob": held}


def prepare(v):
    perm = data.order()

    def pair(value):
        return p.pred.cal.balanced(p.pred.ridge.grouped(value, perm))

    def complement(value):
        return np.stack([value, -value])

    margins = v["logits"][..., 0] - v["logits"][..., 1]
    normal, direct, flipped = map(pair, margins)
    trace = v["roleTrace"]
    u = trace[:, 0, 3]
    np.testing.assert_array_equal(u, -trace[:, 1, 3])
    step = trace[:, :, 6] * v["sensitivity"]
    ext = data.previous.mix.fit(
        direct, pair(np.tanh(trace[:, 0, 0])), pair(trace[:, 0, 1])
    )
    scores = np.stack(
        [
            np.stack([normal, flipped]),
            complement(direct),
            complement(pair(margins[1] + u)),
            np.stack([pair(margins[1] + s) for s in step.T]),
            complement(ext["score"]),
            np.zeros((2, 112)),
            complement(normal),
        ]
    )
    answer = calibrate(scores)
    np.testing.assert_allclose(answer["prob"][4, 0], ext["prob"][0], atol=1e-12, rtol=0)
    actual = (margins[[0, 2]] - margins[1]).T
    signed = (np.sign(step) * np.sign(actual)).astype(int)
    evaluation = perm >= 128
    count = np.stack(
        [
            ((step != 0) & evaluation[:, None]).sum(0),
            ((signed > 0) & evaluation[:, None]).sum(0),
        ]
    )
    return {
        **answer,
        "externalBeta": ext["beta"],
        "externalRatio": ext["ratio"],
        "externalLoss": ext["loss"],
        "requested": step,
        "observed": actual,
        "alignment": count,
    }


def report():
    x = io.load(data.TEXT, pins[5922])
    a = io.load(initial.DEST, pins[5925])
    rows, checks = [], []
    for i in range(2):
        raw, check = read(i, x)
        rows.append(prepare(raw))
        checks.append(check)
    results = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    results.update(policy.prepare(results["prob"], a))
    return {
        "run": 5926,
        "registration": data.REG,
        "sources": [pins[n] for n in (5922, 5923, 5924, 5925)],
        "audit": checks,
        "models": p.MODELS,
        "arms": ARMS,
        "rules": policy.RULES,
        "axes": "score=backbone,method,role,calibration then held. prob retains only held. mask=backbone,method,policy,alert pattern,tool. alignment=backbone,nonzero or aligned,role for held displays.",
    }, results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
