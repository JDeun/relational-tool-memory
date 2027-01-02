"""LUFF private kernel readouts. Only training interventions supply labels."""

import numpy as np
from rtm_repair_memodaydory_luff_grade import ARMS


def _labels(calls, n):
    data = np.asarray(calls)
    if (
        data.shape != (n, 2, 3)
        or data.dtype.kind not in "iu"
        or not np.isin(data, (0, 1)).all()
    ):
        raise ValueError("Expected binary training calls")
    effects = data[:, :, 1:] != data[:, :, :1]
    if not np.all(effects.sum(axis=-1) == 1):
        raise ValueError("Each epoch must identify one cause")
    return np.where(effects[:, 0, 0] != effects[:, 1, 0], 1.0, -1.0)


def _unit(rows):
    data = np.asarray(rows, dtype=np.float64)
    norm = np.linalg.norm(data, axis=-1)
    if not np.isfinite(norm).all():
        raise ArithmeticError("Nonfinite feature norm")
    return data / np.where(norm > 0, norm, 1.0)[..., None], norm


def _bits(mask):
    return "".join("1" if bit else "0" for bit in mask)


def _proof(replay, restore_scores, original, cached_scores):
    def same(i, j):
        return bool(
            replay[i].tobytes() == replay[j].tobytes()
            and restore_scores[i].tobytes() == restore_scores[j].tobytes()
        )

    def agrees(i):
        return bool(
            np.max(np.abs(replay[i].astype(np.float64) - original[i])) <= 1e-10
            and np.max(np.abs(restore_scores[i] - cached_scores[i])) <= 1e-10
            and np.array_equal(restore_scores[i] > 0, cached_scores[i] > 0)
        )

    return {
        "restoredRead": same(0, 2),
        "reappliedRead": same(1, 3),
        "baselineRead": agrees(0),
        "oppositeRead": agrees(1),
        "correctionScoreChanged": bool(np.any(restore_scores[0] != restore_scores[1])),
        "correctionDecisionChanged": bool(
            np.any((restore_scores[0] > 0) != (restore_scores[1] > 0))
        ),
    }


def _fit(cache, training, n, width, lexical_width, replay_rows):
    def array(key, shape):
        x = np.asarray(cache[key])
        if x.shape != shape:
            raise ValueError("Unexpected shape for " + key)
        return x

    y = _labels(training["calls"], n)
    m = array("m", (2 * n,)).astype(np.float64)
    role = array("role", (2 * n,))
    if not (
        np.isclose(np.abs(m), 1, atol=1e-7, rtol=0)
        | np.isclose(np.abs(m), 1 / 3, atol=1e-7, rtol=0)
    ).all():
        raise ValueError("Invalid history strength")
    if not np.isin(role, (0, 1)).all():
        raise ValueError("Invalid role")
    sign = np.sign(m)
    signed_y = y * sign[:n]
    alpha = np.empty((len(ARMS), n))
    scores = np.empty_like(alpha)
    flipped = np.empty_like(alpha)
    penalty = 0.1 * np.eye(n)

    def solve(name, gram, labels, alt=None, signed=False):
        i = ARMS.index(name)
        alpha[i] = np.linalg.solve(gram[:n] + penalty, labels)
        scores[i] = gram[n:] @ alpha[i]
        if signed:
            scores[i] *= sign[n:]
            flipped[i] = -scores[i]
        elif alt is None:
            flipped[i] = scores[i]
        else:
            flipped[i] = alt @ alpha[i]

    def transfer(name, source, test, basis):
        # No training examples from the alternative readout enter the fit.
        i = ARMS.index(name)
        alpha[i] = alpha[ARMS.index(source)]

        def predict(x):
            return (_unit(x)[0] @ basis.T) @ alpha[i]

        if name == "inverted":
            scores[i], flipped[i] = predict(test[0]), predict(test[1])
        else:
            scores[i] = sign[n:] * predict(test)
            flipped[i] = -scores[i]

    def paired(key):
        return array(key, (2, 2 * n, width))

    def fit_pair(name, primary, other):
        x = _unit(primary)[0]
        basis = x[:n]
        alt = _unit(other[n:])[0] @ basis.T
        solve(name, x @ basis.T, y, alt)
        return basis.copy()

    original, opposite = paired("internal")
    reference = fit_pair("internal", original, opposite)
    transfer("inverted", "internal", paired("inverted")[:, n:], reference)
    fit_pair("output", *paired("output"))
    fit_pair("reversed", opposite, original)
    unsigned = _unit(np.where(m[:, None] > 0, original, opposite))[0]
    solve("unsigned", unsigned @ unsigned[:n].T, y)
    del unsigned

    # Only training columns of each kernel are needed for fitting and inference.
    joint = np.zeros((2 * n, n))
    for name in ("direct2", "zero", "lexical"):
        size = lexical_width if name == "lexical" else width
        x = _unit(array(name, (2 * n, size)))[0]
        gram = x @ x[:n].T
        joint += gram
        if name == "zero":
            solve("zero", gram, y)
            solve("direct4", gram, signed_y, signed=True)
            for alternative in ("front", "back"):
                transfer(
                    alternative,
                    "direct4",
                    array(alternative, (2 * n, width))[n:],
                    x[:n],
                )
        else:
            solve(name, gram, signed_y, signed=True)
        del x, gram
    joint /= 3
    h = (joint + joint * joint) / 2
    solve("interaction", h, signed_y, signed=True)
    prod = m[:, None] * m[None, :n]
    alt = h[n:] * (1 - prod[n:] + prod[n:] ** 2) / 3
    solve("quadratic", h * (1 + prod + prod**2) / 3, y, alt)

    replay = array("restore", (4, replay_rows, width))
    normalized, restore_norm = _unit(replay)
    base = ARMS.index("internal")
    restore_scores = np.stack([(row @ reference.T) @ alpha[base] for row in normalized])
    raw = {
        "trainLabels": y,
        "alpha": alpha,
        "scores": scores,
        "flipScores": flipped,
        "restoreNorm": restore_norm,
        "restoreScores": restore_scores,
    }
    if not all(np.isfinite(x).all() for x in raw.values()):
        raise ArithmeticError("Invalid readout")
    proof = _proof(
        replay,
        restore_scores,
        paired("internal")[:, n : n + replay_rows],
        (scores[base, :replay_rows], flipped[base, :replay_rows]),
    )
    weak = np.abs(m[n:]) < 0.5
    predictions = {}
    for i, name in enumerate(ARMS):
        bits = scores[i] > 0
        flip = flipped[i] > 0
        predictions[name] = {
            "bits": _bits(bits),
            "flip": _bits(flip),
            "ask": _bits(weak & (bits != flip)),
            "prior": _bits(m[n:] > 0),
            "weak": _bits(weak),
            "role": _bits(role[n:]),
        }
    return predictions, raw, proof


def fit(cache, training):
    """Return decisions, private FP64 arrays in ARMS order, and replay checks."""
    return _fit(cache, training, 512, 6144, 1024, 8)
