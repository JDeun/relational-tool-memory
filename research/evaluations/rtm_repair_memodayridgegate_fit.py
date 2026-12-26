"""R8880. Fit only on the old policy evidence and source-conditioned reports."""

import numpy as np
import rtm_repair_memodaynotice_data as old
import rtm_repair_memodayridgegate_data as data


def group(obs):
    h = obs["histories"]
    b = h[..., 1] == h[..., 2]
    uncertain = (obs["changed"] == 1) | (b[:, 0] != b[:, 1])
    return np.where(obs["calls"] == 1, 0, np.where(uncertain, 1, 2))


def features(raw):
    """Each report yields four logits, with roles A and B kept separate."""
    x = raw["scores"]
    d = raw["directScores"]
    if x.shape != (64, 7, 4, 2, 2) or d.shape != (64, 2, 4, 2, 2):
        raise ValueError("Expected all source-conditioned report decisions")
    off = np.broadcast_to(x[:, :1], d.shape)
    return (
        np.stack([d, off, x[:, 1:3], x[:, 3:5]], axis=1)
        .astype(np.float64)
        .reshape(64, 4, 2, 4, 4)
    )


def solve(x, y):
    n, p = x.shape
    return np.linalg.solve(x.T @ x + 0.1 * n * np.eye(p), x.T @ y)


def fit_reader(raw, truth):
    inputs = features(raw)
    if not np.isfinite(inputs).all():
        raise ValueError("Non-finite scores")
    mean = np.empty((2, 4, 4))
    scale = np.empty_like(mean)
    one = np.empty_like(mean)
    dual = np.empty((2, 4, 8))
    for lang in range(2):
        target = (
            (2 * truth[lang::2].astype(np.float64) - 1).transpose(0, 2, 1).reshape(-1)
        )
        if target.sum() != 0 or not np.isin(target, [-1, 1]).all():
            raise ValueError("Expected balanced signs for the training reports")
        for method in range(4):
            a = inputs[lang::2, method]
            center = a.mean(axis=(0, 1, 2))
            sd = a.std(axis=(0, 1, 2))
            sd[sd == 0] = 1.0
            mean[lang, method] = center
            scale[lang, method] = sd
            x = (a - center) / sd
            one[lang, method] = solve(x.reshape(-1, 4), target)
            pair = np.concatenate([x, x[:, ::-1]], axis=-1)
            dual[lang, method] = solve(pair.reshape(-1, 8), target)
    return {"mean": mean, "scale": scale, "one": one, "dual": dual}


def reliability(g, correct):
    count = np.bincount(g, minlength=3)
    hits = np.bincount(g[correct], minlength=3)
    return {"count": count, "hits": hits, "weight": (hits + 1.0) / (count + 2.0)}


def report():
    truth = old.labels()
    calibrated = reliability(
        group(old.read(8853)), old.read(8854)["choice"] == truth["source"]
    )
    methods = [fit_reader(old.read(n), truth["truth"]) for n in (8855, 8856)]
    return {
        "run": 8880,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in range(8853, 8857)],
        "layout": "Mean and population scale by model, language, direct/off/internal/explicit, 4 digit logits in mapping-major order. One/dual standardized ridge coefficients, own before opposite. Reliability by checked, unchecked ambiguous, unchecked stable.",
    }, calibrated | {k: np.stack([r[k] for r in methods]) for k in methods[0]}


if __name__ == "__main__":
    data.io.save(data.file(8880, "fit"), *report())
