"""R6346. Verify external heads and derive success directly from first choice."""

import numpy as np
import rtm_repair_midpoint_score as score

io = score.io
PINS = score.PINS
policy = score.policy
DEST = policy.file(6346, "verify")


def replay(u, trust, w):
    feat = u["features"]
    midpoint = feat.copy()
    midpoint[..., 0] = feat[..., 1]
    midpoint[..., 3] = 0.0
    midpoint[..., 4] = feat[..., 1] * feat[..., 2]
    diff = feat - midpoint
    np.testing.assert_allclose(diff, u["centered"], rtol=0, atol=1e-10)
    bounded = np.clip(diff / u["scale"], -3, 3)
    probability = np.stack([trust, 1 - trust], -1)
    x = (
        bounded[None, :, None, None]
        * u["link"][None, :, :, None, :, None]
        * probability[:, None, None, :, :, None]
    ).reshape(2, 48, 4, 64, 12)
    result = []
    for j in range(2):
        out = []
        for i in range(2):

            def dense(y, k="", i=i, j=j):
                return y @ w[f"ext{i}_{k}weight"][j].T + w[f"ext{i}_{k}bias"][j]

            value = dense(x[j]) if i == 0 else dense(np.tanh(dense(x[j], "0.")), "2.")
            out.append(value[..., 0])
        result.append(out)
    return np.asarray(result)


def report():
    a = io.load(score.data.DEST, PINS[6328])
    v = io.load(score.earlier.DEST, PINS[6339])
    p = io.load(policy.DEST, PINS[6344])
    s = io.load(score.DEST, PINS[6345])
    law = io.load(score.earlier.ex.dev.DEST, PINS[6311])["law"].mean(0)
    b = io.load(policy.scope.previous.train.DEST, PINS[6274])
    errors = []
    for i, name in enumerate(policy.NAMES):
        _, u = policy.models(i, name)
        _, w = score.earlier.ex.dev.policy.models(i, name)
        ext = replay(u, b["probability"][:, 0], w)
        errors.append(abs(ext - p["scores"][i, :, 3:5]).max())
    if max(errors) > 2e-5:
        raise ValueError("External head replay")
    chances = []
    for winner in (0, 1):
        high = v["topic"][:, None] ^ a["cases"][:, 1 - winner]
        hit = p["choice"] == high[..., None]
        chances.append((hit @ law[:, winner]).mean(-1))
    selected = sum(chances)
    high, low, _ = v["rates"].T
    predicted = 1 - high + selected[..., None] * (high - low)
    np.testing.assert_allclose(predicted, s["value"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        s["value"][..., 0::2], s["value"][..., 1::2], atol=1e-12, rtol=0
    )
    return {
        "run": 6346,
        "registration": policy.run.REG,
        "sources": [
            PINS[k]
            for k in (6274, 6307, 6308, 6311, 6328, 6339, 6342, 6343, 6344, 6345)
        ],
        "layout": "Probability the first inspection hits the higher risk operation by model, seed, arm and report. Integration over hidden winner and six observations. External error is maximum absolute logit discrepancy.",
    }, {
        "selected": selected,
        "deviation": abs(predicted - s["value"]).max((-1, -2)),
        "external": np.array(errors),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
