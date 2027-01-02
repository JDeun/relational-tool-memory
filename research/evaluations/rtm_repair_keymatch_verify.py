"""R6821. Recompute key affinities, paired actions and expected utilities in NumPy."""

import numpy as np
import rtm_repair_keymatch_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6821, "verify")
MODELS = ("qwen", "gemma")
BANK = ("internal", "uniform", "episode", "relation", "bad", "restored")
ARMS = (*BANK, "off", "tangent", "average", "neutral", "lexical")
SHAPE = (48, 2, 2, 16)
EQUAL = np.testing.assert_array_equal
TOL = 1e-6
TIE = 1e-12


def _float(v, shape):
    if v.shape != shape or v.dtype.kind != "f" or not np.isfinite(v).all():
        raise ValueError("Missing or invalid floating-point record")
    return v.astype(float, copy=False)


def _weights(similarity):
    # Direct exponentiation is safe because scores are bounded by four.
    z = np.exp(4 * similarity)
    return z / z.sum(1, keepdims=True)


def grams(prompt):
    text = prompt.partition("\n")[0].casefold()
    if len(text) < 3:
        raise ValueError("Incomplete prompt body")
    return set(zip(text, text[1:], text[2:]))


def lexical(prompt, anchor, index):
    if any(v.shape != (96,) or v.dtype.kind != "U" for v in (prompt, anchor)):
        raise ValueError("Unexpected layout for display pairs")
    groups = []
    for bank in (prompt, anchor):
        first = [s.partition("\n")[0] for s in bank]
        EQUAL(first[::2], first[1::2])
        groups.append([grams(s) for s in first[::2]])
    new, old = groups
    similarities = np.array(
        [
            [len(body & old[j]) / len(body | old[j]) for j in keys]
            for body, keys in zip(new, index, strict=True)
        ]
    )
    return _weights(similarities)


def _unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if (norm == 0).any() or not np.isfinite(norm).all():
        raise ValueError("Degenerate centered query")
    return v / norm


def affinities(query, old, index):
    """Match keys only within a display orientation. Recover cosines from distances."""
    if (
        query.ndim != 3
        or len(query) != 96
        or not query.size
        or index.shape != (48, 4)
        or index.dtype.kind not in "iu"
        or index.min() < 0
        or index.max() >= 48
        or (np.diff(np.sort(index, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("Expected four distinct in-range keys per request")
    query = _float(query, query.shape)
    old = _float(old, query.shape)
    result = np.empty((96, 4, query.shape[1]))
    for side in (0, 1):
        keys = old[side::2][index]
        center = keys.mean(1)
        delta = _unit(keys - center[:, None]) - _unit(query[side::2] - center)[:, None]
        similarity = 1 - np.sum(delta * delta, axis=-1) / 2
        result[side::2] = _weights(similarity)
    return result


def _paired(v):
    diff = v[..., 0] - v[..., 1]
    return 0.5 * (diff[::2] - diff[1::2])


def _margins(history, lex, run):
    logits = _float(run["logits"], (96, 6, 2, *SHAPE[1:], 2))
    off = _float(run["off"], (96, 2))
    EQUAL(logits[:, 0], logits[:, 5])
    result = np.empty((len(ARMS), *SHAPE))
    # First balance the option order, then cancel the even signal in the two writes.
    pair = _paired(logits)
    result[:6] = np.moveaxis((pair[:, :, 0] - pair[:, :, 1]) / 2, 1, 0)
    result[6] = _paired(off)[:, None, None, None]
    x, y = np.moveaxis(history.sum(-1), -1, 0)
    if abs(x).max() > 1 + TOL or abs(y).max() > 1 + TOL:
        raise ValueError("History outside the signed range")
    r = run["r"].astype(float)
    derivative = _float(run["derivative"], r.shape)
    left = (r * derivative).sum(1)
    right = ((1 - r) * derivative).sum(1)
    first = (left[::2] - left[1::2]) / 2
    second = (right[::2] - right[1::2]) / 2
    result[7] = first[:, None, None, None] * x - second[:, None, None, None] * y
    average = r.reshape(48, 2, -1).mean((1, 2))
    for i, w in enumerate((average, np.full(48, 0.5), lex), 8):
        result[i] = w[:, None, None, None] * (x + y) - y
    return result


def _sign(values):
    return np.where(abs(values) <= TIE, 0, np.sign(values)).astype(np.int8)


def verify(data, run, j, edge, path):
    """Check one backbone's saved outputs without a model or task labels at inference."""
    p = _float(data["p"], (2, 48))[j]
    history = _float(data["history"], (*SHAPE, 2, 2))
    if p.min() < 0 or p.max() > 1:
        raise ValueError("Unexpected prior")
    index = data["index"]
    weight = affinities(run["query"], run["oldQuery"], index)
    saved = _float(run["weight"], weight.shape)
    lexical_weight = lexical(data["prompt"], data["anchor"], index)
    actual_lex = _float(data["lexical"], (48, 4))
    for recorded in (saved, actual_lex):
        if recorded.min() < 0 or recorded.max() > 1:
            raise ValueError("Invalid key probability")
        np.testing.assert_allclose(recorded.sum(1), 1, rtol=0, atol=TOL)
    pp = p[index]
    expected_r = np.einsum("nkh,nk->nh", weight, np.repeat(pp, 2, axis=0))
    r = _float(run["r"], expected_r.shape)
    w_error = abs(weight - saved).max()
    r_error = abs(expected_r - r).max()
    l_error = abs(lexical_weight - actual_lex).max()
    if max(w_error, r_error, l_error) > TOL or r.min() < -TOL or r.max() > 1 + TOL:
        raise ValueError("Incorrect key matching or retrieved value")
    live = _float(run["live"], (4, 3, 2))
    if live.min() < 0 or live.max() > 0.002:
        raise ValueError("Full and partial model executions differ")
    lex = (pp * lexical_weight).sum(-1)
    expected = _margins(history, lex, run)
    margin = _float(run["margin"], expected.shape)
    error = abs(margin - expected).max((1, 2, 3, 4))
    if error.max() > TOL:
        raise ValueError("Margin reconstruction failed")
    sign = _sign(margin)
    EQUAL(sign, _sign(expected))
    EQUAL(sign[0], sign[5])
    edge = _float(edge, (48, 2, 16))
    if abs(edge).max() > 1 + 1e-12:
        raise ValueError("Invalid target utility")
    plus = 0.61375 + 0.21375 * edge[None, :, None]
    utility = np.where(sign > 0, plus, np.where(sign < 0, 1.2275 - plus, 0.61375))
    path = _float(path, utility.shape)
    path_error = abs(path - utility).max()
    if path_error > 1e-12:
        raise ValueError("Incorrect expected reward")
    return {
        "weightError": w_error,
        "rError": r_error,
        "lexicalError": l_error,
        "marginError": error,
        "pathError": path_error,
        "liveError": live.max((0, 1)),
        "restored": np.asarray(True),
        "changed": np.count_nonzero(sign[0] != sign[4]),
        "passed": np.asarray(True),
    }


def report():
    if (
        tuple(src.ARMS) != ARMS
        or tuple(src.BANK) != BANK
        or tuple(src.MODELS) != MODELS
    ):
        raise ValueError("Unexpected method order")
    data = io.load(src.DEST, PINS[6817])
    g = io.load(src.file(6820, "score"), PINS[6820])
    if g["path"].shape != (2, len(ARMS), *SHAPE):
        raise ValueError("Missing model grades")
    rows = []
    for j, name in enumerate(MODELS):
        n = 6818 + j
        run = io.load(src.file(n, name), PINS[n])
        rows.append(verify(data, run, j, g["edge"], g["path"][j]))
    out = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    for key in ("weight", "r", "lexical", "margin", "path", "live"):
        out["max" + key.capitalize() + "Error"] = out[key + "Error"].max()
    return {
        "run": 6821,
        "registration": REG,
        "sources": [PINS[n] for n in range(6817, 6821)],
        "models": MODELS,
        "arms": ARMS,
        "freeze": [PINS[6818], PINS[6819]],
        "layout": (
            "Model first. Maximum deviations for four-key probability, historical preference, "
            "character overlap control and expected reward. Margin error retains the reader. "
            "Live error retains two replay verifications. Changed counts sign differences after "
            "corruption. Restoration requires exact recovery of raw paired logits and decisions."
        ),
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
