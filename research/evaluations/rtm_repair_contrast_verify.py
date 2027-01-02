"""R6833. Independent SVD fits, retrieval weights and signed reward checks."""

import numpy as np
import rtm_repair_contrast_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6833, "verify")
READERS = (
    "contrast",
    "single",
    "late",
    "rotated",
    "direct",
    "output",
    "outSearch",
    "lexical",
    "uniform",
    "neutral",
)
SHAPE = (48, 2, 2, 16)
TOL = 1e-12
PAIR = np.array([[1.0, -1.0], [-1.0, 1.0]]) / 4
SINGLE = np.array([[1.0, -1.0], [0.0, 0.0]]) / 2


def _real(x, shape):
    if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected a finite real-valued array of the registered shape")
    return x.astype(np.float64, copy=False)


def _design(hidden, operator, layers):
    # Combine the four roles and placements before centering any features.
    raw = np.einsum("nrold,ro->nld", hidden, operator)[:, layers, :]
    delta = raw - raw[:48].mean(0)
    size = np.linalg.norm(delta, axis=-1, keepdims=True)
    if not np.isfinite(size).all() or (size == 0).any():
        raise ValueError("Degenerate centered layer")
    return (delta / size).reshape(96, -1) / np.sqrt(len(layers))


def _svd(features, labels):
    """Fit the unnormalised sum-of-squares ridge objective with unit penalty."""
    left, singular, right = np.linalg.svd(features[:48], full_matrices=False)
    coef = right.T @ ((singular / (1 + singular**2))[:, None] * (left.T @ labels))
    return features[48:] @ coef


def _groups(groups, index):
    if (
        groups.shape != (12, 4)
        or groups.dtype.kind not in "iu"
        or not np.array_equal(np.sort(groups.ravel()), np.arange(48))
        or index.shape != (48, 4)
        or index.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid historical groups or retrieval indices")
    keys = np.sort(groups, axis=1)
    eq = (np.sort(index, axis=1)[:, None, :] == keys[None, :, :]).all(-1)
    if not (eq.sum(0) == 4).all() or not (eq.sum(1) == 1).all():
        raise ValueError("Each tool-language cell must supply four complete matches")
    return keys


def ridge(hidden, p, groups):
    if hidden.ndim != 5 or not hidden.size:
        raise ValueError("Missing hidden features")
    hidden = _real(hidden, (96, 2, 2, 3, hidden.shape[-1]))
    target = 2 * p - 1
    rotated = np.empty_like(target)
    rotated[groups] = target[groups[:, [3, 0, 1, 2]]]
    both = _svd(_design(hidden, PAIR, [0, 1]), np.column_stack([target, rotated]))
    single = _svd(_design(hidden, SINGLE, [0, 1]), target[:, None])
    late = _svd(_design(hidden, PAIR, [2]), target[:, None])
    return np.stack((both[:, 0], single[:, 0], late[:, 0], both[:, 1]))


def retrieve(run, p, groups, index, lexical):
    z = ridge(run["hidden"], p, groups)
    logits = _real(run["logits"], (96, 2, 2, 2))
    # Apply both orientation signs directly to the last two logits.
    f = np.einsum("nroc,ro,c->n", logits[48:], PAIR, [1.0, -1.0])
    output = np.exp(-np.logaddexp(0, -f))
    query = np.vstack((z, 2 * output - 1))
    keys = p[index]
    # A row-wise offset independent of the chosen key cancels after normalisation.
    values = 8 * query[..., None] * (keys - keys.mean(-1, keepdims=True))
    weights = np.exp(values)
    weights /= weights.sum(-1, keepdims=True)
    retrieval = (weights * keys).sum(-1)
    probability = np.vstack(
        (
            retrieval[:4],
            np.clip(0.5 + 0.5 * z[0], 0, 1),
            output,
            retrieval[4],
            (keys * lexical).sum(-1),
            keys.mean(-1),
            np.full(48, 0.5),
        )
    )
    return z, weights[:4], probability


def _error(expected, recorded):
    saved = _real(recorded, expected.shape)
    np.testing.assert_allclose(saved, expected, rtol=0, atol=TOL, equal_nan=False)
    return abs(expected - saved)


def verify(data, runs, policy, edge, path):
    p = _real(data["p"], (2, 48))
    history = _real(data["history"], (*SHAPE, 2, 2))
    edge = _real(edge, (48, 2, 16))
    index = data["index"]
    groups = _groups(data["groups"], index)
    lexical = _real(data["lexical"], (48, 4))
    if (
        len(runs) != 2
        or p.min() < 0
        or p.max() > 1
        or abs(history.sum(-1)).max() > 1 + 1e-6
        or abs(edge).max() > 1 + TOL
        or lexical.min() < 0
        or lexical.max() > 1
    ):
        raise ValueError("Invalid probabilities, evidence or reward directions")
    np.testing.assert_allclose(lexical.sum(-1), 1, atol=TOL, rtol=0)
    rows = [retrieve(run, p[j], groups, index, lexical) for j, run in enumerate(runs)]
    z, w, r = (np.stack(col) for col in zip(*rows, strict=True))
    errors = {
        "zError": _error(z, policy["z"]).max(-1),
        "weightError": _error(w, policy["weight"]).max((-1, -2)),
        "probabilityError": _error(r, policy["probability"]).max(-1),
    }
    x, y = np.moveaxis(history.sum(-1), -1, 0)
    score = r[..., None, None, None] * (x + y) - y
    action = np.where(abs(score) <= TOL, 0, np.sign(score)).astype(np.int8)
    if policy["choice"].shape != action.shape or policy["choice"].dtype.kind != "i":
        raise ValueError("Incomplete action record")
    np.testing.assert_array_equal(action, policy["choice"])
    plus = 0.61375 + 0.21375 * edge[:, None]
    expected = np.where(action > 0, plus, np.where(action < 0, 1.2275 - plus, 0.61375))
    errors["pathError"] = _error(expected, path).max((-1, -2, -3, -4))
    return {
        **errors,
        "maxError": np.asarray(max(v.max() for v in errors.values())),
        "passed": np.asarray(True),
    }


def report():
    if tuple(src.MODELS) != ("qwen", "gemma") or tuple(src.READERS) != READERS:
        raise ValueError("Unexpected backbone or reader order")
    data = io.load(src.DEST, PINS[6828])
    runs = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 6829)
    ]
    policy = io.load(src.file(6831, "policy"), PINS[6831])
    score = io.load(src.file(6832, "score"), PINS[6832])
    return {
        "run": 6833,
        "registration": REG,
        "sources": [PINS[n] for n in range(6828, 6833)],
        "freeze": PINS[6831],
        "readers": READERS,
        "models": src.MODELS,
        "layout": (
            "Independent thin-SVD fit on old examples only. Maximum errors by model "
            "and reader, first four readers for regression and retrieval. All signed "
            "choices must match exactly before comparing the complete path utility table."
        ),
    }, verify(data, runs, policy, score["edge"], score["path"])


if __name__ == "__main__":
    io.save(DEST, *report())
