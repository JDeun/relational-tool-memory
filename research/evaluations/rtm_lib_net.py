"""Candidate-level causal recurrence and controls for library-link forecasting.

Each event sees three previously disclosed snapshots, oldest first. No parameter
is updated while processing a held-out event. Scores are raw, before masking.
"""

import math

import numpy as np

MODES = ("inside", "removed", "late", "linear")


def _init(seed, mode):
    if mode not in MODES:
        raise ValueError(mode)
    rng = np.random.default_rng(seed)

    def weight(*dims):
        return rng.standard_normal(dims) / math.sqrt(dims[0])

    if mode == "linear":
        return [weight(44)]
    return [weight(8, 8), np.zeros(8), weight(8, 8), weight(12, 8), weight(8)]


def _features(x, r):
    x, r = np.asarray(x, dtype=np.float64), np.asarray(r, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != 8 or r.shape != (*x.shape[:2], 3, 12):
        raise ValueError("expected x=(N,C,8), r=(N,C,3,12)")
    if not np.isfinite(x).all() or not np.isfinite(r).all():
        raise ValueError("nonfinite features")
    return x, r


def _slices(shape):
    # Bound temporary activations, while keeping each candidate set intact.
    size = max(1, 8192 // max(1, shape[1]))
    for i in range(0, shape[0], size):
        yield slice(i, i + size)


def _forward(state, x, r, mode):
    if mode == "linear":
        (w,) = state
        return x @ w[:8] + r.reshape(-1, 36) @ w[8:], None
    if mode not in MODES:
        raise ValueError(mode)
    u, bias, w, v, a = state
    states = [np.tanh(x @ u + bias)]
    for t in range(3):
        update = states[-1] @ w + states[0]
        if mode == "inside":
            update += r[:, t] @ v
        states.append(np.tanh(update))
    read = states[-1]
    pooled = correction = None
    if mode == "late":
        pooled = (r[:, 0] + 2.0 * r[:, 1] + 4.0 * r[:, 2]) / 7.0
        correction = np.tanh(pooled @ v)
        read = read + correction
    return read @ a, (states, read, pooled, correction)


def predict(state, x, r, mode, sign=1):
    """Return unmasked logits for all candidates. sign modifies only relations."""
    x, r = _features(x, r)
    out = np.empty(x.shape[:2], dtype=np.float64)
    for block in _slices(x.shape):
        rel = r[block].reshape(-1, 3, 12)
        if sign != 1:
            rel = rel * sign
        scores, _ = _forward(state, x[block].reshape(-1, 8), rel, mode)
        out[block] = scores.reshape(out[block].shape)
    return out


def reference(state, x, r):
    """Independent external expansion of the inside model, without _forward."""
    x, r = _features(x, r)
    u, bias, w, v, a = state
    out = np.empty(x.shape[:2], dtype=np.float64)
    for block in _slices(x.shape):
        start = np.tanh(np.einsum("nci,ij->ncj", x[block], u) + bias)
        history = np.einsum("ncti,ij->nctj", r[block], v)
        h = start
        for event in np.moveaxis(history, 2, 0):
            h = np.tanh(start + event + np.einsum("nci,ij->ncj", h, w))
        out[block] = np.einsum("nci,i->nc", h, a)
    return out


def _backward(grad, state, x, r, mode, cache, delta):
    if mode == "linear":
        grad[0][:8] += x.T @ delta
        grad[0][8:] += r.reshape(-1, 36).T @ delta
        return
    _, _, w, _, a = state
    states, read, pooled, correction = cache
    grad[4] += read.T @ delta
    dh = delta[:, None] * a
    if mode == "late":
        grad[3] += pooled.T @ (dh * (1 - correction**2))
    residual = np.zeros_like(dh)
    for t in (2, 1, 0):
        dz = dh * (1 - states[t + 1] ** 2)
        grad[2] += states[t].T @ dz
        if mode == "inside":
            grad[3] += r[:, t].T @ dz
        residual += dz
        dh = dz @ w.T
    # h0 is both the starting hidden state and the residual input at every step.
    z0 = (dh + residual) * (1 - states[0] ** 2)
    grad[0] += x.T @ z0
    grad[1] += z0.sum(axis=0)


def _loss_grad(state, x, r, valid, labels, mode):
    """Accumulate the full-batch gradient before a single optimizer update."""
    grad = [np.zeros_like(p) for p in state]
    count = int(np.count_nonzero(labels.sum(axis=1)))
    if not count:
        raise ValueError("no supervised events")
    loss = 0.0
    for block in _slices(x.shape):
        xx = x[block].reshape(-1, 8)
        rr = r[block].reshape(-1, 3, 12)
        keep = valid[block]
        target = labels[block]
        scores, cache = _forward(state, xx, rr, mode)
        raw = scores.reshape(keep.shape)
        high = np.where(keep, raw, -np.inf).max(axis=1, keepdims=True)
        high[~keep.any(axis=1)] = 0
        shifted = raw - high
        e = np.exp(np.where(keep, shifted, -np.inf))
        z = e.sum(axis=1, keepdims=True)
        z[z == 0] = 1
        mass = target.sum(axis=1, keepdims=True)
        loss += float((mass * np.log(z)).sum() - (target * shifted).sum())
        delta = (mass * e / z - target) / count
        _backward(grad, state, xx, rr, mode, cache, delta.ravel())
    return loss / count, grad


def fit(x, r, valid, labels, seed, mode):
    """Fit 64 full-batch Adam updates. Return arrays and pre/post training loss."""
    x, r = _features(x, r)
    valid = np.asarray(valid)
    labels = np.asarray(labels, dtype=np.float64)
    if (
        valid.dtype.kind != "b"
        or valid.shape != x.shape[:2]
        or labels.shape != valid.shape
    ):
        raise ValueError("expected boolean mask and target weights of shape (N,C)")
    if not np.isfinite(labels).all() or (labels < 0).any() or labels[~valid].any():
        raise ValueError("labels outside available candidates")
    mass = labels.sum(axis=1)
    if not np.all((mass == 0) | (np.abs(mass - 1.0) <= 1e-10)):
        raise ValueError("each supervised event needs unit label mass")
    state = _init(seed, mode)
    first = [np.zeros_like(a) for a in state]
    second = [np.zeros_like(a) for a in state]
    trace = []
    for step in range(1, 66):
        value, grad = _loss_grad(state, x, r, valid, labels, mode)
        if not math.isfinite(value):
            raise ArithmeticError("nonfinite objective")
        if step in (1, 65):
            trace.append(value)
        if step == 65:
            break
        for i, g in enumerate(grad):
            first[i] = 0.9 * first[i] + 0.1 * g
            second[i] = 0.999 * second[i] + 0.001 * (g * g)
            state[i] -= (
                0.02
                * (first[i] / (1 - 0.9**step))
                / (np.sqrt(second[i] / (1 - 0.999**step)) + 1e-8)
            )
    return state, trace
