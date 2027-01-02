"""R6043. Calibrate on development feedback and commit all model and direct decisions."""

import json

import numpy as np
import rtm_trace_direct as direct
import rtm_trace_feed as feed

data = feed.data
io = feed.io
PINS = feed.PINS
DEST = data.data.file(6043, "trace-plan")
ARMS = (
    "joint",
    "episode",
    "relation",
    "off",
    "outside",
    "static",
    "discount",
    "pool",
    "always",
    "never",
    "oracle",
    "lastObserved",
)
CUT = (2.4 - 0.65) / (8 * 0.7 - 1 + 0.3**8)


def calibrate(x, y):
    # Ridge on the standardized slope. Constant outputs learn a single base rate.
    if (
        x.ndim != 1
        or x.shape != y.shape
        or not np.all((y >= 0) & (y <= 1))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid development margins")
    sd = x.std()
    scale = sd if sd > 1e-7 else 1.0
    features = np.column_stack([(x - x.mean()) / scale, np.ones(len(x))])
    coef = np.zeros(2)
    ridge = np.diag([1e-3, 0])
    for _ in range(40):
        p = 0.5 + 0.5 * np.tanh((features @ coef) / 2)
        grad = features.T @ (p - y) / len(x) + ridge @ coef
        if np.max(abs(grad)) < 1e-10:
            return np.array([coef[0] / scale, coef[1] - x.mean() * coef[0] / scale])
        curvature = features.T @ (features * (p * (1 - p))[:, None]) / len(x) + ridge
        delta = np.linalg.solve(curvature, grad)
        coef -= delta / max(1, np.linalg.norm(delta) / 2)
    raise ValueError("Calibration did not converge")


def predict(raw, ab):
    y = raw * ab[..., 0, None] + ab[..., 1, None]
    return 0.5 + 0.5 * np.tanh(y / 2)


def neural(i, x):
    name = feed.MODELS[i]
    path = data.data.file(6041 + i, "trace-" + name)
    raw = io.load(path, PINS[6041 + i])
    return readout(i, x, raw, path, feed, 6040, data.REG, 128)


def readout(i, x, raw, path, source, start, reg, n):
    m = json.loads(path.read_text())
    if not (
        m["registration"] == reg
        and m["source"] == PINS[start]
        and m["revision"] == json.loads(source.DEST.read_text())["revisions"][i]
        and m["ordinary"] == [6, 0]
        and m["offGap"] < 1e-3
        and m["ratio"] <= 0.20001
        and all(n == 8 and e < 1e-3 for n, e in m["live"])
        and m["arms"] == list(ARMS[:5])
        and 0 <= m["internal"] - m["external"] < 74
    ):
        raise ValueError("Training or frozen reader mismatch")
    draw = np.random.default_rng(603904).integers(len(x["trainY"]), size=(160, 64))
    np.testing.assert_array_equal(draw, raw["draw"])
    for k in ("state", "replay"):
        np.testing.assert_array_equal(raw[k][0], raw[k][2])
    ab = np.stack([calibrate(z, x["devY"]) for z in raw["devX"]])
    scores = predict(raw["query"], ab)[:, np.argsort(source.order())].reshape(
        5, len(source.WORLDS), n, 24
    )
    gap = raw["replay"][..., 0] - raw["replay"][..., 1]
    alt = predict((gap[..., 0] - gap[..., 1]) / 2, ab[0])
    np.testing.assert_array_equal(alt[0], alt[2])
    if not np.allclose(alt[0], scores[0, 0, : alt.shape[1], 12], atol=1e-5, rtol=0):
        raise ValueError("Different replay at the original timestep")
    return scores, ab, alt


def policies(keys, counts, error):
    flags = direct.predict(keys, counts)
    z = np.moveaxis(flags, -1, 0).reshape(3, *error.shape)
    # Extra diagnostic only. Carry the latest estimable disagreement rate.
    y, ok = feed.targets(counts)
    last = np.full_like(y, 0.5)
    for t in range(1, 24):
        last[:, t] = np.where(ok[:, t - 1], y[:, t - 1], last[:, t - 1])
    return np.concatenate(
        [
            z,
            np.stack(
                [
                    error * 0,
                    error * 0 + 1,
                    2 * error * (1 - error),
                    last.reshape(error.shape),
                ]
            ),
        ]
    )


def report():
    v = io.load(data.DEST, PINS[6039])
    x = io.load(feed.DEST, PINS[6040])
    r, keys, counts = feed.held(v)
    control = policies(keys, counts, r["error"])
    results = [neural(i, x) for i in range(2)]
    prob = np.stack([np.concatenate([z[0], control]) for z in results])
    if not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("Probability out of range")
    choices = prob < CUT
    np.testing.assert_array_equal(choices[0, 5:], choices[1, 5:])
    # A suffix change cannot alter any earlier decision.
    for w, t in ((1, 12), (2, 8), (3, 12)):
        np.testing.assert_array_equal(choices[:, :, w, :, :t], choices[:, :, 0, :, :t])
    return {
        "run": 6043,
        "registration": data.REG,
        "arms": ARMS,
        "threshold": CUT,
        "sources": [PINS[n] for n in range(6039, 6043)],
        "layout": "Model, arm, condition, independent stream, timestep. Oracle uses hidden reliability, lastObserved is diagnostic only. Revisions are probability before/false/rebuilt.",
    }, {
        "prob": prob,
        "choice": choices,
        "ab": np.stack([z[1] for z in results]),
        "revision": np.stack([z[2] for z in results]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
