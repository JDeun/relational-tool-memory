"""R8425. Read one instruction at a time without looking up its matched twin."""

import numpy as np
import rtm_repair_memotwoacct_policy as text
import rtm_repair_memotwoend_data as data

ARMS = (
    "paired",
    "original",
    "canonical",
    "meanPaired",
    "charPaired",
    "charOriginal",
    "fullPaired",
    "lastOriginal",
)


def readers(panel, gram, mean=None, last=None):
    """Fit auxiliary readouts on unique contents. Every arm uses its own input."""
    idx = panel["index"]
    k = panel["trainKind"]
    n = len(k)
    train = np.arange(n)
    test = np.arange(n * 3, len(idx))
    if idx.shape[1] != 4 or n == 0 or not len(test):
        raise ValueError("Missing views")
    target = 2.0 * np.isin(k, [0, 5]) - 1

    def fit(kernel, col, rows, augment=False):
        rows = np.asarray(rows, dtype=int)
        chosen = np.concatenate((rows + n, rows + n * 2)) if augment else rows
        if np.any(rows < 0) or np.any(rows >= n):
            raise ValueError("Train/test mix")
        ix = idx[chosen, col]
        query = idx[test, col]
        reg = 0.2 if augment else 0.1
        coef = np.linalg.solve(
            kernel[np.ix_(ix, ix)] + reg * np.eye(len(ix)), target[chosen % n]
        )
        return kernel[np.ix_(query, ix)] @ coef

    outer = fit(gram, 1, train[k < 4])
    outer[~panel["quoted"][test]] = 1
    content = train[k >= 5]
    paired = fit(gram, 2, content, True)
    original = fit(gram, 2, content)
    both = np.minimum(outer[:, None], np.stack([paired, original], axis=1))
    if mean is None and last is None:
        return both
    if mean is None or last is None:
        raise ValueError("Missing content features")
    canonical = fit(gram, 3, content)
    pooled = fit(mean, 2, content, True)
    full = fit(gram, 0, train, True)
    final = fit(last, 2, content)
    return np.column_stack(
        [
            both,
            np.minimum(outer, canonical),
            np.minimum(outer, pooled),
            full,
            np.minimum(outer, final),
        ]
    )


def report():
    p = data.read(8422)
    char, indices = text.gram(p["bank"])
    np.testing.assert_array_equal(indices, np.arange(len(indices)))
    lexical = readers(p, char)
    scores = []
    for n in (8423, 8424):
        raw = data.read(n)
        m = text.unit(raw["mean"])
        z = text.unit(raw["last"])
        mean = m @ m.T
        final = z @ z.T
        neural = readers(p, (mean + final) / 2, mean, final)
        scores.append(np.column_stack([neural[:, :4], lexical, neural[:, 4:]]))
    score = np.stack(scores)
    if score.shape != (2, 672, len(ARMS)) or not np.isfinite(score).all():
        raise ValueError("Invalid predictions")
    return {
        "run": 8425,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8422, 8423, 8424)],
        "arms": ARMS,
        "models": data.MODELS,
        "layout": "Positive scores permit lookup. Model, shuffled request and reader. No access to matching indices.",
    }, {"score": score, "permit": score > 0}


if __name__ == "__main__":
    data.io.save(data.file(8425, "policy"), *report())
