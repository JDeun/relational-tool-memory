"""R2055. Calibrate nonlinear departures using two history panels at a time."""

import sys

import numpy as np
import rtm_carry_transfer_basis as basis
import torch

size = basis.size
PATH = basis.PATH.with_name("rtm-autoresearch-2055-size-crossfit.npz")
ARMS = ("internal", "erase", "refit", "extended")
LAMBDA = 0.1


def fit(x, y, mass):
    assert x.ndim == 2 and y.shape == mass.shape == (len(x),) and (mass > 0).all()
    w = mass / mass.sum()
    mu = w @ x
    sigma = np.sqrt(w @ ((x - mu) ** 2))
    safe = np.where(sigma > 1e-14, sigma, 1.0)
    h = (x - mu) / safe
    h[:, (sigma <= 1e-14) | (np.ptp(x, axis=0) == 0)] = 0
    bias = w @ y
    gram = (h.T * w) @ h + np.eye(x.shape[1]) * LAMBDA
    beta = np.linalg.solve(gram, (h.T * w) @ (y - bias)) / safe
    return np.r_[bias - mu @ beta, beta]


def design(c, q, p):
    assert c.shape == (len(q), 4) and q.shape == p.shape == (len(c),)
    return np.column_stack([c, c * q[:, None], c * (p - q)[:, None]])[:, 1:]


def crossfit(c, q, p, ext, target, mass, fold):
    assert target.shape == mass.shape == fold.shape == p.shape == q.shape == ext.shape
    assert set(fold) == {0, 1, 2}
    a = design(c, q, p)
    b = design(c, q, ext)
    result = np.full((4, len(a)), np.nan)
    weights = np.zeros((3, 4, 12))
    for j in range(3):
        inside = fold != j
        test = ~inside

        def learn(f, inside=inside):
            return fit(f[inside], target[inside], mass[inside])

        weights[j, 0] = learn(a)
        # Remove the raw nonlinear residual after fitting, retaining the
        # intercept and all coefficients in the original coordinates.
        weights[j, 1, :8] = weights[j, 0, :8]
        weights[j, 2, :8] = learn(a[:, :7])
        weights[j, 3] = learn(b)
        for k, w in enumerate(weights[j]):
            u = b if k == 3 else a
            result[k, test] = w[0] + u[test] @ w[1:]
    assert np.isfinite(result).all()
    return result, weights


def prepare(lock):
    assert basis.sha(basis.PATH) == lock
    with np.load(basis.PATH, allow_pickle=False) as stored:
        source = str(stored["source"])
        assert str(stored["prior"]) == size.SMALL
        assert tuple(stored["names"]) == basis.SIZES
        simple, extended = stored["simple"], stored["extended"]
    assert basis.sha(size.frozen.PATH) == source
    size.size.params()
    _, held, _, w, _ = size.model.inputs()
    x, state, keep, valid = held
    rows = x[valid].numpy()
    mass = w[None, :, None].expand_as(valid)[valid].numpy()
    y, _ = size.trial.trial.evidence()
    mask = valid.numpy()
    ix = np.where(mask)[0]
    fold = ix // 128
    target = (y - keep.numpy())[mask]
    with np.load(size.size.WEIGHTS) as small, np.load(size.frozen.PATH) as large:
        raw = np.column_stack([small["scores"][0, mask], large["internal"]])
    c = basis.context(rows)
    q = basis.interaction(rows) @ simple
    ext = basis.extended(rows) @ extended
    scores = torch.zeros((2, 4, *mask.shape), dtype=keep.dtype)
    weights = []
    for i in range(2):
        s, coeff = crossfit(c, q[:, i], raw[:, i], ext[:, i], target, mass, fold)
        weights.append(coeff)
        scores[i][:, valid] = torch.from_numpy(s)
    forecast = size.baseline.direct.project(state, scores, keep)
    assert torch.equal(forecast[:, :, ~valid], keep[~valid].expand(2, 4, -1))
    return {
        "forecast": forecast.numpy(),
        "weights": np.stack(weights),
        "source": np.array(lock),
        "sizes": np.array(basis.SIZES),
        "arms": np.array(ARMS),
        "penalty": np.array(LAMBDA),
        "fold": np.arange(384) // 128,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare(sys.argv[1])
    size.model.source.data.data.save(PATH, doc)
