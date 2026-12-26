"""CPU reference for candidate selection and action supervision, in float64."""

import numpy as np


def initial(seed):
    rng = np.random.default_rng(seed)
    return np.r_[
        1.0,
        0.0,
        rng.uniform(-1 / np.sqrt(6), 1 / np.sqrt(6), 168),
        rng.uniform(-1 / np.sqrt(24), 1 / np.sqrt(24), 24),
    ]


def predict(w, raw, support, match):
    # Batch over initializations and losses. Keep every candidate distinct.
    layer = w[:, 2:146].reshape(-1, 6, 24)
    pre = (raw.reshape(-1, 6) @ layer) + w[:, None, 146:170]
    h = np.tanh(pre).reshape(len(w), -1, 8, 24)
    value = np.einsum("tbkh,th->tbk", h, w[:, 170:])
    score = w[:, 0, None, None] * (32 * support) + w[:, 1, None, None] * (6 * match)
    shifted = score - score.max(-1, keepdims=True)
    logs = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
    mass = np.exp(logs)
    output = (value * mass).sum(-1)
    return output, h, value, logs, mass


def objective(w, raw, support, match, labels, y, aux):
    pred, h, v, lp, a = predict(w, raw, support, match)
    hot = np.eye(8)[labels]
    only = (v * hot).sum(-1)
    weight1, weight2 = aux[:, 0:1], aux[:, 1:2]

    def binary(out):
        return np.logaddexp(0, out) - y * out

    def derivative(out):
        return (np.exp(-np.logaddexp(0, -out)) - y) / len(y)

    loss = binary(pred) - weight1 * (lp * hot).sum(-1) + weight2 * binary(only)
    d = derivative(pred)[..., None]
    dv = d * a + (weight2 * derivative(only))[..., None] * hot
    ds = d * a * (v - pred[..., None]) + (weight1 / len(y))[..., None] * (a - hot)
    dh = dv[..., None] * w[:, None, None, 170:] * (1 - h * h)
    g = np.empty_like(w)
    g[:, 0] = (ds * (32 * support)).sum((1, 2))
    g[:, 1] = (ds * (6 * match)).sum((1, 2))
    g[:, 2:146] = (raw.reshape(-1, 6).T @ dh.reshape(len(w), -1, 24)).reshape(
        len(w), -1
    )
    g[:, 146:170] = dh.sum((1, 2))
    g[:, 170:] = np.einsum("tbk,tbkh->th", dv, h)
    return loss.mean(-1), g


def fit(x, train, steps, seeds):
    w = np.repeat(np.stack([initial(s) for s in seeds]), 4, axis=0)
    aux = np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (len(seeds), 1))
    v = np.zeros_like(w)
    m = np.zeros_like(w)
    trace = []
    for t, rows in enumerate(steps, 1):
        kept = rows[x["keep"].reshape(-1)[rows]]
        if len(kept) == 0:
            raise ValueError("Empty batch after masking")
        i, s = divmod(kept, 8)
        loss, g = objective(
            w,
            x["raw"][i, s],
            x["support"][i],
            x["match"][i] * x["reply"][i, None],
            x["label"][i],
            train[i, s],
            aux,
        )
        norm = np.linalg.norm(g, axis=1)
        g /= np.maximum(norm[:, None], 1.0)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= 0.02 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        trace.append(np.column_stack((loss, norm, w[:, :2])))
    return w.reshape(len(seeds), 4, 194), np.stack(trace, axis=1).reshape(
        len(seeds), 4, len(steps), 4
    )


def apply(x, params):
    w = params.reshape(-1, 194)
    out = []
    picks = []
    for start in range(128, 256, 16):
        rows = slice(start, start + 16)
        raw = x["raw"][rows].reshape(-1, 8, 6)
        support = x["support"][rows].repeat(8, axis=0)
        match = x["match"][rows].repeat(8, axis=0)
        outputs = []
        choices = []
        for received in (0, -1, 1):
            y, _, _, lp, _ = predict(w, raw, support, received * match)
            outputs.append(y.reshape(*params.shape[:2], 16, 8))
            choices.append(lp[:, ::8].argmax(-1).reshape(*params.shape[:2], 16))
        out.append(np.stack(outputs, axis=3))
        picks.append(np.stack(choices, axis=3))
    return np.concatenate(out, axis=2), np.concatenate(picks, axis=2)
