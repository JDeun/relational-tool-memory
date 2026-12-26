"""R5693. Fit a continuation score to the signed value of another observation."""

from numbers import Integral

import numpy as np

WIDTH = 32
STEPS = 400
FLOOR = 1e-8
UNIT = 0.001


def _features(x):
    x = np.asarray(x)
    if (
        x.ndim != 2
        or x.shape[1] != WIDTH
        or not len(x)
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected a nonempty finite 32-column feature matrix")
    return x.astype(np.float64, copy=False)


def predict(params, x):
    """Replay the final linear scores in NumPy. Positive scores continue."""
    x = _features(x)

    def field(key, shape):
        value = np.asarray(params[key])
        if (
            value.shape != shape
            or value.dtype != np.float64
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Expected finite FP64 {key} of shape {shape}")
        return value

    center = field("center", (WIDTH,))
    scale = field("scale", (WIDTH,))
    if not (scale >= FLOOR).all():
        raise ValueError("Feature scales must be at least 1e-8")
    w1, b1 = field("w1", (WIDTH, WIDTH)), field("b1", (WIDTH,))
    w2, b2 = field("w2", (1, WIDTH)), field("b2", (1,))
    hidden = np.tanh(((x - center) / scale) @ w1.T + b1)
    scores = (hidden @ w2.T + b2)[:, 0]
    if not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite continuation score")
    return scores


def fit(x, target, train, seed):
    """Train on selected rows only and return the final FP64 weights and scores."""
    import torch
    from torch import nn

    x = _features(x)
    target, train = np.asarray(target), np.asarray(train)
    if (
        train.shape != (len(x),)
        or train.dtype.kind != "b"
        or not train.any()
        or target.shape != train.shape
        or target.dtype.kind not in "iuf"
        or not isinstance(seed, Integral)
        or isinstance(seed, bool)
        or not -(2**63) <= seed < 2**64
    ):
        raise ValueError(
            "Expected a training mask, aligned signed gains and an integer seed"
        )
    gains = target[train].astype(np.float64, copy=False)
    if not np.isfinite(gains).all():
        raise ValueError("Training gains must be finite")
    sample = x[train]
    center = sample.mean(axis=0)
    scale = np.maximum(sample.std(axis=0, ddof=0), FLOOR)
    normalized = (x - center) / scale
    if not np.isfinite(normalized).all() or not np.isfinite(scale).all():
        raise ArithmeticError("Nonfinite feature normalization")

    with torch.inference_mode(False), torch.enable_grad():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            model = nn.Sequential(
                nn.Linear(WIDTH, WIDTH, device="cpu", dtype=torch.float64),
                nn.Tanh(),
                nn.Linear(WIDTH, 1, device="cpu", dtype=torch.float64),
            )
        inputs = torch.from_numpy(normalized[train])
        labels = torch.asinh(torch.from_numpy(gains) / UNIT)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        history = np.empty(STEPS, dtype=np.float64)
        for i in range(STEPS):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(inputs)[:, 0], labels)
            history[i] = loss.detach().item()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            prediction = model(torch.from_numpy(normalized))[:, 0].numpy().copy()
    if not np.isfinite(history).all() or not np.isfinite(prediction).all():
        raise ArithmeticError("Nonfinite training result")
    result = {
        "center": center,
        "scale": scale,
        "w1": model[0].weight.detach().numpy().copy(),
        "b1": model[0].bias.detach().numpy().copy(),
        "w2": model[2].weight.detach().numpy().copy(),
        "b2": model[2].bias.detach().numpy().copy(),
        "history": history,
        "prediction": prediction,
    }
    np.testing.assert_allclose(predict(result, x), prediction, atol=1e-10, rtol=1e-12)
    return result
