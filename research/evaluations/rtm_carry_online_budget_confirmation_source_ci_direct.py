"""R5728. Matched direct three-class predictors for workflow delays."""

from time import perf_counter

import numpy as np

ARMS = ("frequency", "recent", "knn16", "knn64", "kernel", "linear", "mlp12")
SEEDS = (570300, 570301, 570302)
BATCH_SEEDS = (572900, 572901, 572902)
STEPS = 96
_FIELDS = (("linear_w", "linear_b"), ("mlp_w1", "mlp_b1", "mlp_w2", "mlp_b2"))


def _features(x):
    x = np.asarray(x)
    if (
        x.ndim != 3
        or not len(x)
        or x.shape[1:] != (2, 8)
        or x.dtype != np.float64
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite float64 features of shape [n,2,8]")
    return x.reshape(len(x), 16)


def _classes(x, shape):
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind not in "iu" or not ((0 <= x) & (x < 3)).all():
        raise ValueError("Expected aligned integer class IDs in [0,2]")
    return x.astype(np.int64, copy=False)


def _train(x, y, order, seed, method):
    import torch
    from torch import nn

    torch.random.default_generator.manual_seed(seed)
    kw = {"dtype": torch.float64, "device": "cpu"}
    if method == 0:
        model = nn.Linear(16, 3, **kw)
    else:
        model = nn.Sequential(
            nn.Linear(16, 12, **kw), nn.Tanh(), nn.Linear(12, 3, **kw)
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    history = np.empty((STEPS, 2))
    for i, idx in enumerate(order):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        history[i] = loss.item(), norm.item()
        optimizer.step()
    weights = [p.detach().numpy().copy() for p in model.parameters()]
    return history, weights


def fit(x, y):
    """Train linear and width-12 tanh controls on identical replacement batches.

    Weights and traces are numeric arrays for pickle-free archival. History
    axes are seed, method, step, (pre-step loss, pre-clip gradient norm).
    Timings include model and optimizer creation but exclude importing Torch.
    """
    import torch

    x = _features(x)
    y = _classes(y, (len(x),))
    order = np.stack(
        [
            np.random.Generator(np.random.PCG64(seed)).integers(
                len(x), size=(STEPS, 64)
            )
            for seed in BATCH_SEEDS
        ]
    )
    result = {
        "order": order,
        "history": np.empty((3, 2, STEPS, 2)),
        "seconds": np.empty((3, 2)),
        "parameters": np.zeros(2, dtype=np.int64),
    }
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        with (
            torch.random.fork_rng(devices=[]),
            torch.inference_mode(False),
            torch.enable_grad(),
        ):
            inputs = torch.from_numpy(x.copy())
            classes = torch.from_numpy(y.copy())
            for i, seed in enumerate(SEEDS):
                for method, names in enumerate(_FIELDS):
                    start = perf_counter()
                    history, weights = _train(inputs, classes, order[i], seed, method)
                    result["seconds"][i, method] = perf_counter() - start
                    result["history"][i, method] = history
                    result["parameters"][method] = sum(w.size for w in weights)
                    for name, value in zip(names, weights, strict=True):
                        if i == 0:
                            result[name] = np.empty((3, *value.shape))
                        result[name][i] = value
    finally:
        torch.set_num_threads(previous_threads)
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ArithmeticError("Nonfinite direct control fit")
    return result


def _neighbors(x, y, z):
    if len(x) < 64:
        raise ValueError("The direct controls require at least 64 training rows")
    target = np.eye(3)[y]
    output = np.empty((len(z), 3, 3))
    # Bound the distance workspace. A stable sort respects training chronology
    # for ties, including exact matches on the sixteenth or sixty-fourth row.
    chunk = max(1, 65536 // len(x))
    for start in range(0, len(z), chunk):
        part = z[start : start + chunk]
        distance2 = ((part[:, None] - x) ** 2).sum(axis=-1)
        idx = np.argsort(distance2, axis=1, kind="stable")[:, :64]
        labels = target[idx]
        neighbors = np.take_along_axis(distance2, idx, axis=1)
        weights = np.exp(-neighbors / np.maximum(neighbors[:, 15:16], 1e-12))
        weights *= 64 / weights.sum(axis=1, keepdims=True)
        values = output[start : start + chunk]
        values[:, 0] = (labels[:, :16].sum(axis=1) + 1) / 19
        values[:, 1] = (labels.sum(axis=1) + 1) / 67
        values[:, 2] = (np.einsum("ij,ijk->ik", weights, labels) + 1) / 67
    return output


def _neural(params, z):
    def field(name, shape):
        value = np.asarray(params[name])
        if (
            value.shape != (3, *shape)
            or value.dtype != np.float64
            or not np.isfinite(value).all()
        ):
            raise ValueError("Expected finite packed FP64 control weights")
        return value

    linear = z @ field("linear_w", (3, 16)).transpose(0, 2, 1)
    linear += field("linear_b", (3,))[:, None]
    h = z @ field("mlp_w1", (12, 16)).transpose(0, 2, 1)
    h = np.tanh(h + field("mlp_b1", (12,))[:, None])
    mlp = h @ field("mlp_w2", (3, 12)).transpose(0, 2, 1)
    mlp += field("mlp_b2", (3,))[:, None]
    logits = np.stack((linear, mlp), axis=2).transpose(1, 0, 2, 3)
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return probs / probs.sum(axis=-1, keepdims=True)


def predict(fit_dict, x, y, z, recent):
    """Return [query, seed, arm, class] probabilities using only fit weights.

    Training features and labels must be in chronological order. Recent IDs
    are the four completed training-threshold classes visible at each query.
    """
    x, z = _features(x), _features(z)
    y = _classes(y, (len(x),))
    recent = _classes(recent, (len(z), 4))
    result = np.empty((len(z), 3, len(ARMS), 3))
    result[:, :, 0] = (np.bincount(y, minlength=3) + 1) / (len(y) + 3)
    result[:, :, 1] = ((np.eye(3)[recent].sum(axis=1) + 1) / 7)[:, None]
    result[:, :, 2:5] = _neighbors(x, y, z)[:, None]
    result[:, :, 5:] = _neural(fit_dict, z)
    if not np.isfinite(result).all() or not np.allclose(
        result.sum(axis=-1), 1, rtol=0, atol=1e-12
    ):
        raise ArithmeticError("Invalid direct control probabilities")
    return result
