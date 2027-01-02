"""Independent NumPy evaluation of learned relation scores and log estimates.

Inputs are the raw window of past logs, a two-probe selection and the two
revealed logs. Only numerical coefficients are shared with the trained model.
"""

import numpy as np


def _mlp(params, name, features):
    # Flat, contiguous feature rows keep the dense operations independent of
    # any PyTorch module or supplied hidden state.
    def weight(layer, param):
        return np.asarray(params[f"{name}.{layer}.{param}"], dtype=np.float64)

    x = features.reshape(-1, features.shape[-1])
    y = np.tanh(x @ weight(0, "weight").T + weight(0, "bias"))
    return (y @ weight(2, "weight").T + weight(2, "bias")).reshape(features.shape[:-1])


def _cosines(window):
    # Mean centering each column separately makes a missing entry contribute
    # zero to both the dot product and the squared norm.
    delta = np.nan_to_num(window - np.nanmean(window, axis=1, keepdims=True))
    norm = np.maximum(np.sqrt((delta**2).sum(axis=1)), 1e-8)
    unit = delta / norm[:, None, :]
    return np.einsum("nti,ntj->nij", unit[:, :, :4], unit[:, :, 4:])


def _relation(h, params):
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 3 or h.shape[1:] != (12, 12):
        raise ValueError("expected twelve past rows for twelve services")
    valid = np.isfinite(h)
    if np.isinf(h).any() or (valid.sum(axis=1) < 9).any():
        raise ValueError(
            "use nan for missing logs and provide at least nine per service"
        )
    sigma = np.clip(np.nanstd(h, axis=1), 0.03, 2.0)
    corr = _cosines(h)
    old = _cosines(h[:, :6])
    new = _cosines(h[:, 6:])
    common = (valid[:, :, :4, None] & valid[:, :, None, 4:]).mean(axis=1)
    args = np.stack([corr, old, new, np.abs(old - new), old * new, common], axis=-1)
    logits = _mlp(params, "write", args)
    relation = corr * np.exp(-np.logaddexp(0.0, -logits))
    return h, sigma, relation


def choose(h, params):
    """Rank probes by their combined impact on the two log contrasts."""
    _, scale, edges = _relation(h, params)
    effects = edges * scale[:, :4, None]
    gain = np.abs(effects[:, 0] - effects[:, 1]) + np.abs(effects[:, 2] - effects[:, 3])
    best = np.argsort(-gain, kind="stable", axis=1)[:, :2]
    return np.sort(best, axis=1)


def _local(target, center, scale):
    x = np.clip((target - center[:, None, :]) / scale[:, None, :], -4.0, 4.0)
    observed = np.isfinite(x)
    last_index = (np.arange(12)[None, :, None] * observed).max(axis=1)
    tail = x[np.arange(len(x))[:, None], last_index, np.arange(4)]
    recent = x[:, -3:]
    usable = np.where(np.isfinite(recent).any(axis=1, keepdims=True), recent, 0.0)
    return np.stack(
        [
            tail,
            np.nanmedian(usable, axis=1),
            np.nanmedian(x[:, 6:], axis=1),
            np.nanmedian(x[:, :6], axis=1),
            np.nanmean(x, axis=1),
            np.log(scale),
            observed.mean(axis=1),
            np.nanmean(np.abs(x[:, -4:]), axis=1),
        ],
        axis=-1,
    )


def predict(h, indices, observed, params):
    """Predict four log latencies, conditioning only on revealed probes."""
    window, sigma, edges = _relation(h, params)
    idx = np.asarray(indices)
    vals = np.asarray(observed, dtype=np.float64)
    n = len(window)
    if (
        idx.shape != (n, 2)
        or idx.dtype.kind not in "iu"
        or np.any((idx < 0) | (idx > 7))
        or (idx[:, 0] == idx[:, 1]).any()
    ):
        raise ValueError("invalid two-probe indices")
    if vals.shape != (n, 2) or np.isinf(vals).any():
        raise ValueError("expected two finite or missing log latencies per row")
    rows = np.arange(n)[:, None]
    med = np.nanmedian(window, axis=1)
    live = np.isfinite(vals)
    cols = idx.astype(np.intp) + 4
    offsets = np.clip(
        (np.where(live, vals, med[rows, cols]) - med[rows, cols]) / sigma[rows, cols],
        -4.0,
        4.0,
    )
    weights = (
        edges[np.arange(n)[:, None, None], np.arange(4)[None, :, None], idx[:, None, :]]
        * live[:, None, :]
    )
    signed = weights * offsets[:, None, :]
    norm = np.abs(weights).sum(axis=-1)
    shift = signed.sum(axis=-1) / (1.0 + norm)
    average = offsets.sum(axis=1) / np.maximum(live.sum(axis=1), 1)
    cross = np.stack(
        [
            np.broadcast_to(average[:, None], norm.shape),
            shift,
            norm,
            np.abs(signed).sum(axis=-1),
        ],
        axis=-1,
    )
    local = _local(window[:, :, :4], med[:, :4], sigma[:, :4])
    estimate = _mlp(params, "read", np.concatenate([local, cross], axis=-1))
    correction = estimate + float(np.asarray(params["amplitude"]).item()) * shift
    return med[:, :4] + sigma[:, :4] * correction
