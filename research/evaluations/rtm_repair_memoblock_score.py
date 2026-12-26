"""R7603. Quantify conditional disturbance and measure the cost on tool questions."""

import numpy as np
import rtm_repair_memoblock_policy as p
import rtm_repair_memofit_score as fit

io, PINS, src = p.io, p.PINS, p.src
DEST = p.file(7603, "score")
LOCK = "5b58046d333a1bd79a94befb31912542b37b4b1c49895a3866df0fb640f45d05"
COMMIT = "0b11df1c03cd2baed72c0f5879f2744cde185f58"


def tool_scores(z):
    arms = z["choices"]
    if arms.shape != (2, 3, 32, 8, 2, 2, 5, 2) or not np.isin(arms, (-1, 0, 1)).all():
        raise ValueError("Unexpected tool choices")
    methods = []
    for v in arms.transpose(1, 0, 2, 3, 4, 5, 6, 7):
        pred = np.stack([fit.pick(v[..., m], z["gate"]) for m in range(2)], -1)
        methods.append(fit.aggregate(fit.integrate(pred)[0]))
    return np.stack(methods, axis=1)


def evaluate(z, raw):
    gate = z["open"]
    tool = z["tool"]
    if (
        gate.shape != (2, 3, 48)
        or gate.dtype.kind != "b"
        or not gate[:, 0].all()
        or tool.shape != (2, 3, 1024)
        or tool.dtype.kind != "b"
        or not tool[:, 0].all()
        or max(r["stressNativeError"].max() for r in raw) > 0.003
    ):
        raise ValueError("Changed interference conditions")
    tv, kl = [np.stack([r[k].sum(-1) for r in raw]) for k in ("tvBlocks", "klBlocks")]
    if (
        tv.shape != (2, 3, 48)
        or kl.shape != tv.shape
        or tv.min() < 0
        or tv.max() > 1
        or kl.min() < -1e-10
        or not np.isfinite(tv).all()
        or not np.isfinite(kl).all()
    ):
        raise ValueError("Invalid distribution")
    diff = np.stack([r["alteredIds"] != r["baseIds"] for r in raw])

    def apply(x):
        return (x[:, None] * gate[:, :, None]).reshape(2, 3, 3, 2, 24).sum((2, 4))

    distance = apply(tv) / 72
    divergence = apply(kl) / 72
    flips = apply(diff)
    admitted = gate.reshape(2, 3, 2, 24).sum(-1)
    function = src.ROWS[:, 2] == src.ROWS[:, 3]
    retained = tool[:, :, function].mean(-1)
    expected = tool_scores(z)
    cost = expected[:, 0] - expected[:, 2]
    ok = (
        (admitted[:, 2] <= 1)
        & (flips[:, 2] <= 1)
        & (distance[:, 2] <= 0.01 + 1e-12)
        & (2 * distance[:, 2] <= distance[:, 0] + 1e-12)
    ).all(1)
    ok &= (
        (admitted[:, 1, 1] - admitted[:, 2, 1] >= 6)
        & (retained[:, 2] >= 0.95)
        & (cost <= 0.005 + 1e-12).all((1, 2))
    )
    return {
        "expected": expected,
        "tv": distance,
        "kl": divergence,
        "flips": flips,
        "admitted": admitted,
        "retained": retained,
        "protected": ok,
        "loss": cost,
    }


def report():
    if LOCK != PINS[7602]:
        raise ValueError("Changed gates")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7597)]
    result = evaluate(io.load(p.DEST, LOCK), raw)
    ref = io.load(fit.DEST, PINS[7600])
    np.testing.assert_allclose(
        result["expected"][:, 0], ref["expected"][..., [0, 12]], atol=1e-12, rtol=0
    )
    return {
        "run": 7603,
        "registration": p.REG,
        "sources": [PINS[7597], PINS[7598], PINS[7600], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "TV, KL and top changes out of 72 per question group. Retained per display. Expected by model, gate, stability and shift/full.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
