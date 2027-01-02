"""A shared nonlinear gate over seven historical failure estimates."""

import numpy as np

_BATCH = 256
_TRAIN = ("inside", "refit", "late")


def _inputs(x):
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[1:] != (7, 3) or x.dtype.kind not in "fiu":
        raise ValueError("expected numeric [B,7,3] expert records")
    if not np.isfinite(x).all() or (x[:, :, 1:] < 0).any():
        raise ValueError("support and age must be finite and nonnegative")
    p = x[:, :, 0]
    if (p <= 0).any() or (p >= 1).any():
        raise ValueError("failure probabilities must be strictly between 0 and 1")
    return x


def _initial(rng):
    def matrix(n, m):
        bound = np.sqrt(6 / (n + m))
        return rng.uniform(-bound, bound, (n, m))

    return {
        "identity": rng.normal(0, 0.1, 7),
        "local": matrix(4, 12),
        "bias": np.zeros(12),
        "read": matrix(4, 12),
        "out": matrix(12, 1)[:, 0],
    }


def _normalize(logits):
    peak = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - peak)
    total = exp.sum(axis=1, keepdims=True)
    return exp / total, (peak + np.log(total))[:, 0]


def _forward(x, w, mode):
    p, count, days = np.asarray(x, dtype=np.float64).transpose(2, 0, 1)
    z = np.clip(np.log(p) - np.log1p(-p), -10, 10) / 5
    age = np.log1p(days) / 6
    local = np.stack(
        (z, np.log1p(count) / 8, age, np.broadcast_to(w["identity"], p.shape)),
        axis=2,
    )
    pre = local @ w["local"] + w["bias"]
    context = None
    if mode in ("off", "refit"):
        activated = hidden = np.tanh(pre)
    else:
        context = np.empty_like(local)
        context[:, :, 0] = z - z[:, :1]
        context[:, :, 1] = z - z[:, 1:2]
        context[:, :, 2] = np.ptp(z, axis=1, keepdims=True)
        context[:, :, 3] = age - age[:, 1:2]
        if mode == "reverse":
            context = context[:, ::-1, :]
        read = context @ w["read"]
        if mode == "late":
            activated = np.tanh(pre)
            hidden = activated + read
        else:
            activated = hidden = np.tanh(pre + read)
    scores = hidden @ w["out"]
    return scores, p, local, context, activated, hidden


def _loss_and_grad(x, y, w, mode):
    """Compute mean binary cross-entropy and its exact gradient for one batch."""
    scores, p, local, context, activated, hidden = _forward(x, w, mode)
    gate, log_mass = _normalize(scores)
    # Conditioning each gate weight on the observed outcome avoids division
    # by a mixture probability that could round to zero or one.
    log_likelihood = np.where(y[:, None] == 1, np.log(p), np.log1p(-p))
    conditioned, log_joint = _normalize(scores + log_likelihood)
    loss = np.mean(log_mass - log_joint)
    ds = (gate - conditioned) / len(y)
    dh = ds[:, :, None] * w["out"]
    dpre = dh * (1 - activated**2)
    dlocal = dpre @ w["local"][3]
    grad = {
        "identity": dlocal.sum(axis=0),
        "local": local.reshape(-1, 4).T @ dpre.reshape(-1, 12),
        "bias": dpre.sum(axis=(0, 1)),
        "read": np.zeros_like(w["read"]),
        "out": np.einsum("ij,ijk->k", ds, hidden),
    }
    if context is not None:
        dread = dh if mode == "late" else dpre
        grad["read"] = context.reshape(-1, 4).T @ dread.reshape(-1, 12)
    return loss, grad


def fit(x, y, seed, mode):
    """Fit three shuffled passes over training records, returning a JSON checkpoint."""
    if mode not in _TRAIN:
        raise ValueError("training mode must be inside, refit or late")
    x = _inputs(x)
    y = np.asarray(y)
    if not len(x) or y.shape != (len(x),) or not np.all((y == 0) | (y == 1)):
        raise ValueError("expected a nonempty binary outcome vector of length B")
    rng = np.random.default_rng(int(seed))
    w = _initial(rng)
    first = {key: np.zeros_like(v) for key, v in w.items()}
    second = {key: np.zeros_like(v) for key, v in w.items()}
    losses = []
    step = 0
    for _ in range(3):
        order = rng.permutation(len(x))
        total = 0.0
        for start in range(0, len(x), _BATCH):
            rows = order[start : start + _BATCH]
            loss, grad = _loss_and_grad(x[rows], y[rows], w, mode)
            total += len(rows) * loss
            step += 1
            for key, g in grad.items():
                first[key] = 0.9 * first[key] + 0.1 * g
                second[key] = 0.999 * second[key] + 0.001 * g**2
                m = first[key] / (1 - 0.9**step)
                v = second[key] / (1 - 0.999**step)
                w[key] -= 0.01 * m / (np.sqrt(v) + 1e-8)
        losses.append(float(total / len(x)))
    return {
        "mode": mode,
        "seed": int(seed),
        "loss": losses,
        "weights": {key: v.tolist() for key, v in w.items()},
    }


def predict(x, state, mode):
    """Predict failure probabilities. Both interventions require inside weights."""
    required = "inside" if mode in ("off", "reverse") else mode
    if required not in _TRAIN or state["mode"] != required:
        raise ValueError("checkpoint is incompatible with prediction mode")
    x = _inputs(x)
    w = {k: np.asarray(v, dtype=np.float64) for k, v in state["weights"].items()}
    result = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), _BATCH):
        rows = slice(start, start + _BATCH)
        scores, p, *_ = _forward(x[rows], w, mode)
        gate, _ = _normalize(scores)
        mixture = (gate * p).sum(axis=1)
        result[rows] = np.clip(mixture, p.min(axis=1), p.max(axis=1))
    return result
