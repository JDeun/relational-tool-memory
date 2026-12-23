"""R8917. Audit the historical reader and two bindings before locking predictions."""

import numpy as np
import rtm_repair_memodaythin_data as data

TOL = 5e-6


def _array(row, key, shape, kind="f"):
    x = row[key]
    if x.shape != shape or x.dtype.kind not in kind or not np.isfinite(x).all():
        raise ValueError(f"Invalid {key} array")
    return x


def _close(actual, expected, key):
    if not np.allclose(actual, expected, atol=TOL, rtol=0, equal_nan=False):
        raise ValueError(f"Inconsistent {key}")


def _reader(obs, raw):
    truth = _array(obs, "trainTruth", (64, 4, 2), "biu")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("Training polarity must be binary")
    hidden = raw["trainHidden"]
    if hidden.ndim != 4 or hidden.shape[-1] < 1 or hidden.dtype != np.float32:
        raise ValueError("Expected float32 training activations")
    width = hidden.shape[-1]
    _array(raw, "trainHidden", (64, 4, 2, width))
    mean, scale, coef = (
        _array(raw, key, (2, width)) for key in ("mean", "scale", "coef")
    )
    if any(x.dtype != np.float64 for x in (mean, scale, coef)) or (scale <= 0).any():
        raise ValueError("Expected float64 reader with positive scales")
    for lang in range(2):
        x = hidden[lang::2].reshape(-1, width).astype(np.float64)
        y = 2 * truth[lang::2].reshape(-1).astype(np.float64) - 1
        center = x.mean(axis=0)
        x -= center
        sd = np.sqrt(np.mean(x * x, axis=0))
        sd[sd == 0] = 1.0
        _close(mean[lang], center, "training mean")
        _close(scale[lang], sd, "training scale")
        x /= sd
        # Stationarity characterizes the unique ridge solution without re-fitting.
        residual = y - x @ coef[lang]
        _close(x.T @ residual, 0.1 * width * coef[lang], "ridge normal equation")
    return width


def _bindings(ep, raw, width):
    choice = _array(ep, "choice", (64,), "biu")
    weight = _array(ep, "weight", (64,))
    if not np.isin(choice, (0, 1)).all() or ((weight < 0) | (weight > 1)).any():
        raise ValueError("Invalid direction or reliability")
    p = np.where(choice == 1, weight, 1.0 - weight)
    binding = _array(raw, "binding", (32, 4, width))
    if binding.dtype != np.float32:
        raise ValueError("Expected float32 memory bindings")
    a, b, first, second = binding.astype(np.float64).transpose(1, 0, 2)
    axis = b - a
    norm2 = np.sum(axis * axis, axis=1)
    if (norm2 == 0).any():
        raise ValueError("Indistinguishable source embeddings")
    for slot, stored in enumerate((first, second)):
        q = p[32 * slot : 32 * (slot + 1)]
        _close(stored, a + q[:, None] * axis, "stored binding")
        recovered = np.sum((stored - a) * axis, axis=1) / norm2
        _close(np.clip(recovered, 0, 1), q, "binding projection")

    timed = np.stack((choice, choice, p, p, choice, np.full(64, 0.5), p))
    intervention = np.stack((p, 1.0 - p, p, p))
    for key, expected in (("timedP", timed), ("interventionP", intervention)):
        observed = _array(raw, key, (*expected.shape, 4))
        _close(observed, expected[..., None], key)


def policy(obs, ep, raw):
    """Use old report labels for the fit check, then decode only signed scores."""
    width = _reader(obs, raw)
    _bindings(ep, raw, width)
    timed = _array(raw, "timedScore", (7, 64, 4))
    pred = (timed > 0).astype(np.int64)
    recorded = _array(raw, "timedPred", pred.shape, "biu")
    if not np.array_equal(pred, recorded):
        raise ValueError("Timed decision differs from the signed score")
    intervention = _array(raw, "interventionScore", (4, 64, 4))
    return {"pred": pred, "intervention": (intervention > 0).astype(np.int64)}


def report():
    obs, ep = data.read(8913), data.read(8914)
    rows = [policy(obs, ep, data.read(n)) for n in (8915, 8916)]
    return {
        "run": 8917,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8913, 8917)],
        "arms": data.ARMS,
        "layout": (
            "Model, method, policy, request. Intervention order is observed, "
            "own flip, other flip and restored. Only positive scores predict yes. "
            "Training statistics, ridge normal equations, slot bindings and "
            "probabilities checked with absolute tolerance 5e-6."
        ),
    }, {key: np.stack([row[key] for row in rows]) for key in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8917, "policy"), *report())
