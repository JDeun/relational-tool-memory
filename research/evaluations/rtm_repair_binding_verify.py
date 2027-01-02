"""R6884. Independent thin SVD, signed read reconstruction and endpoint bound."""

from collections import defaultdict

import numpy as np
import rtm_repair_binding_data as source
from rtm_repair_pairwrite_verify import _fit

REG = "7934e9ced2d8247f8b55c0449bc22d715374c889"
io, PINS, file = source.io, source.PINS, source.file
DEST = file(6884, "verify")
EPS = 1e-12


def project(x, y):
    centered = x - x[:48].mean(0)
    scale, b = _fit(centered[:48], y)
    return centered[48:] @ b / scale


def letters(prompt, y):
    # Collect postings by gram, discarding all columns absent from training.
    postings = defaultdict(lambda: np.zeros(96))
    for i, ticket in enumerate(prompt[:, 1, 1]):
        line = str(ticket).splitlines()[3].casefold()
        for end in range(2, len(line) + 1):
            for width in range(2, min(4, end) + 1):
                postings[line[end - width : end]][i] += 1
    a = np.column_stack([v for v in postings.values() if v[:48].any()])
    df = np.count_nonzero(a[:48], axis=0)
    a *= 1 + np.log(49 / (1 + df))
    a /= np.maximum(1, np.sqrt((a * a).sum(1)))[:, None]
    return project(a, y)


def verify(raw, pairs, y, text):
    weights = np.outer([0.5, -0.5], [0.5, -0.5])
    f = np.einsum("bijd,ij->bd", raw["gradient"].astype(float), weights)
    s, w = _fit((f[pairs[:, 0]] - f[pairs[:, 1]]) * 0.5, np.ones(24))
    shift = f[:48].mean(0) @ w / s
    fit_error = max(
        np.max(abs(raw["coef"] - w)), abs(raw["scale"] - s), abs(raw["offset"] - shift)
    )
    if fit_error > 1e-9:
        raise ValueError("Inconsistent fit")
    tangent = f[48:] @ w / s - shift
    logits = raw["signed"].astype(float)
    read = np.einsum("bijcso,ij,s,o->bc", logits, weights, [0.5, -0.5], [1.0, -1.0])
    signed = read * np.linalg.norm(w) / (0.2 * s) - shift
    clean = np.einsum(
        "bijo,ij,o->b", raw["base"][48:].astype(float), weights, [1.0, -1.0]
    )
    return fit_error, np.stack(
        [signed[:, 0], tangent, project(f, y), clean, signed[:, 1], text]
    )


def bound(scores, keys):
    if (
        scores.shape != (2, 6, 48)
        or not np.isfinite(scores).all()
        or keys.shape != (48,)
        or not np.isin(keys, [-1, 1]).all()
    ):
        raise ValueError("Expected two labeled panels")
    f, t = scores[:, 0], scores[:, 1]
    residual = f - t
    guaranteed = abs(t) > abs(residual) + EPS
    z = scores * keys
    hit = (1 + (z > EPS).astype(int) - (z < -EPS).astype(int)) / 2
    difference = hit[:, 0] - hit[:, 1]
    if (guaranteed & (difference != 0)).any():
        raise ValueError("Sign certificate failed")
    best = np.maximum(hit[:, 0], hit[:, 1]).mean(-1)
    target = np.maximum(0.6, hit[:, 1:].mean(-1).max(-1) + 0.01)
    return {
        "hit": hit,
        "residual": residual,
        "guaranteed": guaranteed,
        "changed": (difference != 0).sum(-1),
        "wins": (difference > 0).sum(-1),
        "losses": (difference < 0).sum(-1),
        "ceiling": best,
        "required": target,
        "excluded": best < target - EPS,
    }


def report():
    data, q, g, policy, score = [
        io.load(file(n, m), PINS[n])
        for n, m in enumerate(("data", "qwen", "gemma", "policy", "score"), 6879)
    ]
    pairs = data["trainPairs"]
    y = np.empty(48)
    y[pairs[:, 0]] = 1
    y[pairs[:, 1]] = -1
    text = letters(data["prompt"], y)
    rows = [verify(raw, pairs, y, text) for raw in (q, g)]
    values = np.stack([v for _, v in rows])
    error = abs(values - policy["score"]).max(-1)
    if error.max() > 1e-9:
        raise ValueError("Score reconstruction failed")
    keys = np.empty(48)
    for idx, v in enumerate(score["pairs"].ravel()):
        keys[v] = (-1) ** idx
    reconstructed = bound(values, keys)
    out = bound(policy["score"], keys)
    for a in (reconstructed, out):
        np.testing.assert_array_equal(a["hit"], score["hit"])
    out.update(fitError=np.array([err for err, _ in rows]), scoreError=error)
    return {
        "run": 6884,
        "registration": REG,
        "sources": [PINS[n] for n in range(6879, 6884)],
        "models": source.MODELS,
        "readers": source.READERS,
        "layout": "Independent training and scores. Certificate requires |t| > |f-t|+1e-12. Ceiling of arbitrary per-request convex mixtures of internal and tangent with true labels. Required = max(60%, best control + 1 point). No estimate of deployable accuracy.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
