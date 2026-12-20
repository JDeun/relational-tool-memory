"""R6286. Fit scalar and linear controls only on previous notice outcomes."""

import numpy as np
import rtm_repair_center_data as data
import rtm_repair_notice_policy as policy
import rtm_repair_notice_target as first
import rtm_repair_stream_score as second

io = data.io
PINS = policy.PINS
DEST = data.file(6286, "calibrate")
GRID = np.arange(7) * 0.25


def linear(z, y):
    mu = z.mean(0)
    sd = z.std(0).clip(1e-8)
    x = np.column_stack([np.ones(len(y)), (z - mu) / sd])
    penalty = np.diag([0.0, 1.0, 1.0, 1.0, 1.0])
    w = np.zeros(5)
    for _ in range(20):
        prob = 1 / (1 + np.exp(-x @ w))
        grad = x.T @ (prob - y) + penalty @ w
        hess = (x.T * (prob * (1 - prob))) @ x + penalty
        w -= np.linalg.solve(hess, grad)
    return mu, sd, w


def row(n, name):
    a = io.load(data.notice.DEST, PINS[6254])
    b = io.load(data.stream.DEST, PINS[6271])
    x = io.load(data.notice.file(6255 + n, name), PINS[6255 + n])
    y = io.load(data.stream.file(6272 + n, name), PINS[6272 + n])
    target_a = io.load(first.DEST, PINS[6259])["topic"][a["family"] >= 3]
    target_b = io.load(second.DEST, PINS[6279])["topic"]
    topic = np.r_[target_a, target_b]
    anchors = {k: [] for k in ("mlpInput", "residual", "gate", "logits")}
    scores = []
    scale = []
    frequencies = []
    for i, (src, cap) in enumerate(((a, x), (b, y))):
        held = src["family"] >= 3
        family = src["family"][held] - 3
        for k, values in anchors.items():
            v = cap[("capture_" if i == 0 else "") + k]
            values.append(v[96:144].reshape(6, 2, 2, 2, v.shape[-1])[3:])
        margins = policy.margin(
            cap["capture_logits" if i == 0 else "logits"][:96]
            .astype(float)
            .reshape(48, 2, 2)
        )
        scale.append(np.sqrt((margins[~held] ** 2).mean()))
        bias = policy.margin(anchors["logits"][-1].astype(float)).mean((1, 2))
        scores.append(
            np.column_stack([margins[held], bias[family], cap["similarity"][held]])
        )
        frequencies.append(
            np.stack(
                [cap["signs"][np.flatnonzero(src["family"] == f)[0]] for f in (3, 4, 5)]
            )
        )
    x = np.vstack(scores)
    correct = ((x[:, 0, None] - GRID * x[:, 1, None] < 0) == topic[:, None]).sum(0)
    mu, sd, w = linear(x, 1 - topic)
    return {
        "dev": x,
        "topic": topic,
        "hits": correct,
        "lambda": GRID[correct.argmax()],
        "mu": mu,
        "sd": sd,
        "w": w,
        "scale": np.repeat(scale, 3),
        "sign": np.concatenate(frequencies),
        **{k: np.concatenate(v) for k, v in anchors.items()},
    }


def report():
    models = policy.NAMES
    out = {"grid": GRID}
    for n, name in enumerate(models):
        out.update({name + "_" + k: v for k, v in row(n, name).items()})
    return {
        "run": 6286,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6254, 6255, 6256, 6259, 6271, 6272, 6273, 6279)],
        "models": models,
        "layout": "Per model, old held residuals and logits grouped by family, channel, topic and display order. Dev rows use only previous notices. First maximizing coefficient selected on the old 48 texts. No new notice read.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
