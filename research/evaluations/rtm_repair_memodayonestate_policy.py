"""R8782. Learn eight digit scores from a single final suffix state."""

import numpy as np
import rtm_repair_memodayonestate_data as data

PENALTY = 0.01


def _digits(pairs, orders):
    if (
        pairs.shape != (64, orders, 2)
        or pairs.dtype.kind not in "iu"
        or pairs.min() < 0
        or pairs.max() > 7
        or np.any(pairs[..., 0] == pairs[..., 1])
    ):
        raise ValueError("Expected distinct pairs of zero-based digits")


def _features(hidden, mean):
    rows = np.asarray(hidden, dtype=np.float64) - mean
    norms = np.linalg.norm(rows, axis=-1, keepdims=True)
    return np.divide(rows, norms, out=rows, where=norms > 0)


def fit(train_hidden, train):
    """Fit independent off, internal and explicit ridge heads without bias."""
    _digits(train, 16)
    if (
        train_hidden.ndim != 4
        or train_hidden.shape[:3] != (64, 5, 16)
        or not train_hidden.shape[-1]
        or not np.isfinite(train_hidden).all()
    ):
        raise ValueError("Expected five complete training traces")
    width = train_hidden.shape[-1]
    means = np.empty((3, width))
    weights = np.zeros((3, width, 8))
    digit = np.eye(8)
    target = (digit[train[..., 0]] - digit[train[..., 1]]).reshape(-1, 8)

    # The off state is identical under opposite labels. Duplication preserves
    # its mean and gives an exactly zero cross-product and unique zero optimum.
    means[0] = train_hidden[:, 0].mean(axis=(0, 1), dtype=np.float64)
    for head, first in ((1, 1), (2, 3)):
        states = train_hidden[:, first : first + 2]
        means[head] = states.mean(axis=(0, 1, 2), dtype=np.float64)
        x = _features(states, means[head])
        flat = x.reshape(-1, width)
        gram = flat.T @ flat
        gram.flat[:: width + 1] += PENALTY
        # X_A.T Y + X_B.T (-Y) avoids forming a second label matrix.
        cross = (x[:, 0] - x[:, 1]).reshape(-1, width).T @ target
        weights[head] = np.linalg.solve(gram, cross)
    return means, weights


def _choose(scores, allowed):
    if (
        allowed.shape[-1] != 2
        or allowed.dtype.kind not in "iu"
        or allowed.min() < 0
        or allowed.max() > 7
        or np.any(allowed[..., 0] >= allowed[..., 1])
    ):
        raise ValueError("Expected two numerically ordered candidate digits")
    pair = np.take_along_axis(scores, allowed, axis=-1)
    return np.where(
        pair[..., 1] > pair[..., 0], allowed[..., 1], allowed[..., 0]
    ).astype(np.int64)


def predict(hidden, mean, weights, allowed):
    """One state and a sorted candidate pair per example. Rows are independent."""
    width = hidden.shape[-1]
    if (
        hidden.shape[:-1] != allowed.shape[:-1]
        or mean.shape != (width,)
        or weights.shape != (width, 8)
    ):
        raise ValueError("Expected one head and a single state per candidate pair")
    return _choose(_features(hidden, mean) @ weights, allowed)


def freeze(raw, train, allowed):
    """Decode learned and native single states, then the separate two-cache control."""
    hidden = raw["hidden"]
    scores = np.asarray(raw["scores"], dtype=np.float64)
    if (
        hidden.shape != (64, 7, 4, raw["trainHidden"].shape[-1])
        or scores.shape != (64, 7, 4, 8)
        or not np.isfinite(hidden).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected seven complete held-out traces")
    means, weights = fit(raw["trainHidden"], train)
    pred = np.stack(
        [
            predict(hidden[:, arm], means[h], weights[h], allowed)
            for arm, h in enumerate((0, 1, 1, 2, 2, 1, 1))
        ],
        axis=1,
    )
    native = _choose(scores, allowed[:, None])
    differences = scores[:, (1, 3)] - scores[:, (2, 4)]
    contrast = _choose(
        np.stack((differences, -differences), axis=2), allowed[:, None, None]
    )
    return pred, native, contrast, means, weights


def report():
    public = data.read(8778)
    _digits(public["future"], 4)
    allowed = np.sort(public["future"], axis=-1)
    rows = [freeze(data.read(n), public["train"], allowed) for n in (8780, 8781)]
    outputs = {
        key: np.stack([row[j] for row in rows])
        for j, key in enumerate(("pred", "native", "contrast"))
    }
    for i, row in enumerate(rows):
        outputs[f"means{i}"], outputs[f"weights{i}"] = row[3:]
    return {
        "run": 8782,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8778, 8782)],
        "penalty": PENALTY,
        "layout": (
            "Pred and native use model, policy, arm, order. Contrast uses model, "
            "policy, internal or explicit, source, order. Head order is off, "
            "internal, explicit. The single-state decoder gets sorted offers only."
        ),
    }, outputs


if __name__ == "__main__":
    data.io.save(data.file(8782, "policy"), *report())
