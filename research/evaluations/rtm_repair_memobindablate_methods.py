"""R8302. Compare clause endpoints, target factorization, and language splits."""

import numpy as np


def _difference(rows):
    rows = np.asarray(rows)
    if (
        rows.ndim != 3
        or rows.shape[:2] != (512, 2)
        or rows.shape[-1] == 0
        or rows.dtype.kind != "f"
    ):
        raise ValueError("Expected floating hidden states for 512 pairs of clauses")
    x = rows.astype(np.float64, copy=False)
    norm = np.linalg.norm(x, axis=2, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("Expected finite nonzero clause vectors")
    unit = x / norm
    return unit[:, 0] - unit[:, 1]


def _ridge(gram, cross, targets):
    return cross @ np.linalg.solve(gram + 0.01 * np.eye(len(gram)), targets)


def ablate(train, labels, test, train_lang, test_lang):
    """Return raw ridge predictions, before any write-scope decision."""
    labels, train_lang, test_lang = map(np.asarray, (labels, train_lang, test_lang))
    if (
        labels.shape != (512, 2)
        or labels.dtype.kind != "i"
        or not np.isin(labels, (-1, 1)).all()
    ):
        raise ValueError("Expected two signed integer labels per training pair")
    for lang in (train_lang, test_lang):
        if (
            lang.shape != (512,)
            or lang.dtype.kind not in "iu"
            or not np.isin(lang, (0, 1)).all()
        ):
            raise ValueError("Expected one binary language index per pair")
    if len(np.unique(train_lang)) != 2:
        raise ValueError("Both languages need training examples")

    x, q = _difference(train["Mean"]), _difference(test["Mean"])
    end, last = _difference(train["End"]), _difference(test["End"])
    if not (x.shape == q.shape == end.shape == last.shape):
        raise ValueError("All captures must use the same hidden width")

    gram = x @ x.T
    cross = q @ x.T
    # Each language-specific dual system excludes all other training examples.
    separate = np.empty((512, 2), dtype=np.float64)
    for lang in (0, 1):
        source = train_lang == lang
        dest = test_lang == lang
        separate[dest] = _ridge(
            gram[np.ix_(source, source)], cross[np.ix_(dest, source)], labels[source]
        )

    allowed = labels[:, 0] * labels[:, 1]
    return {
        "end": _ridge(end @ end.T, last @ end.T, labels),
        "linear": _ridge(gram, cross, allowed),
        "quadratic": _ridge(gram**2, cross**2, allowed),
        "separate": separate,
    }
