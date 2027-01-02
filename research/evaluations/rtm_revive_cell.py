"""A shared-parameter recurrence over raw changes and per-plane joint evidence."""

import numpy as np
from rtm_revive_stream import likelihood

MODES = ("inside", "removed", "late")


def features(h):
    vals = ((h[..., None] >> np.arange(4)) & 1).astype(bool)
    a, b, c = vals[:, :2], vals[:, 1:3], vals[:, 2:]
    x = np.concatenate(
        [np.ones((*a.shape[:2], 1)), (c != b).mean(-1), (c == b).all(-1)], axis=-1
    )
    recent = (b == c).all(-2)
    older = (a == c).all(-2)
    r = np.concatenate([older & ~recent, recent, ~(recent | older)], axis=-1)
    return x.astype(float), r.astype(float)


def init(seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(k, 16)) / np.sqrt(k) for k in (9, 12, 16)] + [
        rng.normal(size=(16, 8)) / 4,
        np.zeros(8),
    ]


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def forward(w, x, r, mode):
    u, v, a, out, bias = w
    link = r if mode == "inside" else np.zeros_like(r)
    first = np.tanh(x[:, 0] @ u + link[:, 0] @ v)
    second = np.tanh(x[:, 1] @ u + link[:, 1] @ v + first @ a)
    late = (
        np.tanh((r[:, 0] + 2 * r[:, 1]) @ v) if mode == "late" else np.zeros_like(first)
    )
    hidden = second + late
    return softmax(hidden @ out + bias), (first, second, late, hidden)


def value_and_grad(w, x, r, mass, mode):
    p, (one, two, last, h) = forward(w, x, r, mode)
    joint = p * mass
    z = joint.sum(1, keepdims=True)
    loss = -np.log(z).mean()
    delta = (p - joint / z) / len(p)
    dh = delta @ w[3].T
    d2 = dh * (1 - two**2)
    d1 = (d2 @ w[2].T) * (1 - one**2)
    v = np.zeros_like(w[1])
    if mode == "inside":
        v = r[:, 0].T @ d1 + r[:, 1].T @ d2
    elif mode == "late":
        v = (r[:, 0] + 2 * r[:, 1]).T @ (dh * (1 - last**2))
    elif mode != "removed":
        raise ValueError(mode)
    return float(loss), [
        x[:, 0].T @ d1 + x[:, 1].T @ d2,
        v,
        one.T @ d2,
        h.T @ delta,
        delta.sum(axis=0),
    ]


def fit(h, y, seed, mode):
    x, r = features(h)
    mass = likelihood(h, y)
    w = init(seed)
    m = [np.zeros_like(z) for z in w]
    s = [np.zeros_like(z) for z in w]
    loss_trace = []
    for i in range(1, 101):
        loss, g = value_and_grad(w, x, r, mass, mode)
        if not np.isfinite(loss):
            raise ValueError("nonfinite")
        if i in (1, 100):
            loss_trace.append(loss)
        for j, grad in enumerate(g):
            m[j] = 0.9 * m[j] + 0.1 * grad
            s[j] = 0.999 * s[j] + 0.001 * grad * grad
            w[j] -= (
                0.02 * (m[j] / (1 - 0.9**i)) / (np.sqrt(s[j] / (1 - 0.999**i)) + 1e-8)
            )
    return w, loss_trace


def read(w, h, mode="inside", sign=1):
    x, r = features(h)
    return forward(w, x, r * sign, mode)


def reference(w, h):
    # Independent feature construction by bit sets and an unrolled affine map.
    u, v, a, out, bias = w
    state = np.zeros((len(h), 16))
    for t in (2, 3):
        changed = h[:, t] ^ h[:, t - 1]
        x = np.column_stack(
            [np.ones(len(h)), np.bitwise_count(changed) / 4, changed == 0]
        )
        new = np.bitwise_or.reduce(changed, axis=1)[:, None]
        saved = np.bitwise_or.reduce(h[:, t] ^ h[:, t - 2], axis=1)[:, None]
        bits = np.array([1, 2, 4, 8])
        valid = (new & bits) == 0
        prior = (saved & bits) == 0
        r = np.column_stack([prior & ~valid, valid, ~(valid | prior)])
        state = np.tanh(np.column_stack([x, r, state]) @ np.vstack([u, v, a]))
    logit = np.einsum("nj,jk->nk", state, out) + bias
    return np.exp(logit - np.logaddexp.reduce(logit, axis=1)[:, None])
