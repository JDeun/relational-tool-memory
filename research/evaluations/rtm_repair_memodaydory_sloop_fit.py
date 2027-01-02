"""Private SLOOP kernel ridge readouts. No validation calls enter fitting."""

import numpy as np
from rtm_repair_memodaydory_sloop_grade import ARMS

_INTERACTION = ("matched2", "matched4", "zero", "lexical")
_RIDGE = 0.1


def _labels(calls, n):
    data = np.asarray(calls)
    if (
        data.shape != (n, 2, 3)
        or data.dtype.kind not in "iu"
        or not np.isin(data, (0, 1)).all()
    ):
        raise ValueError("Expected binary training calls")
    effects = data[:, :, 1:] != data[:, :, :1]
    if not (effects.sum(axis=-1) == 1).all():
        raise ValueError("Each epoch must identify one intervention")
    return np.where(effects[:, 0, 0] != effects[:, 1, 0], 1.0, -1.0)


def _unit(features):
    x = np.asarray(features, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1)
    if not np.isfinite(norm).all():
        raise ArithmeticError("Nonfinite features")
    return x / np.where(norm > 0, norm, 1.0)[..., None], norm


def _features(cache, arm, n, width):
    def rows(name):
        x = np.asarray(cache[name])
        if x.shape != (2 * n, width):
            raise ValueError("Unexpected feature shape for " + name)
        return x

    if arm == "merged":
        # The two fields must be averaged before normalization.
        return (rows("front").astype(np.float64) + rows("back")) * 0.5
    return rows(arm)


def _bits(mask):
    return "".join("1" if bit else "0" for bit in mask)


def _proof(replay, scored, original, original_scores):
    def identical(i, j):
        return bool(
            replay[i].tobytes() == replay[j].tobytes()
            and scored[i].tobytes() == scored[j].tobytes()
        )

    def decision(s):
        return s > 0

    return {
        "restoredRead": identical(0, 2),
        "reappliedRead": identical(1, 3),
        "baselineRead": bool(
            np.max(np.abs(replay[0].astype(np.float64) - original)) < 1e-10
            and np.max(np.abs(scored[0] - original_scores)) < 1e-10
            and np.array_equal(decision(scored[0]), decision(original_scores))
            and np.array_equal(np.abs(scored[0]) < 0.25, np.abs(original_scores) < 0.25)
        ),
        "correctionScoreChanged": bool(np.any(scored[0] != scored[1])),
        "correctionDecisionChanged": bool(
            np.any(decision(scored[0]) != decision(scored[1]))
        ),
    }


def _fit(cache, training, n, width, lexical_width, replay_rows):
    y = _labels(training["calls"], n)
    row_norm = np.ones((len(ARMS), 2 * n))
    alpha = np.empty((len(ARMS), n))
    scores = np.empty_like(alpha)
    penalty = _RIDGE * np.eye(n)
    # Only train-train and validation-train blocks are ever constructed.
    joint = np.zeros((2 * n, n))

    def solve(index, gram):
        alpha[index] = np.linalg.solve(gram[:n] + penalty, y)
        scores[index] = gram[n:] @ alpha[index]

    for i, arm in enumerate(ARMS):
        if arm in ("inverted", "interaction"):
            continue
        features = _features(
            cache, arm, n, lexical_width if arm == "lexical" else width
        )
        x, row_norm[i] = _unit(features)
        gram = x @ x[:n].T
        if arm in _INTERACTION:
            joint += gram
        solve(i, gram)
        if arm == "internal":
            reference = x[:n].copy()
        del x, gram, features

    joint /= len(_INTERACTION)
    solve(ARMS.index("interaction"), (joint + joint * joint) / 2)

    base = ARMS.index("internal")
    inv = ARMS.index("inverted")
    # Role reversal is inference-only. The corresponding training rows in
    # cache["inverted"] are deliberately not consulted.
    alt = _features(cache, "inverted", n, width)[n:]
    test, row_norm[inv, n:] = _unit(alt)
    row_norm[inv, :n] = row_norm[base, :n]
    alpha[inv] = alpha[base]
    scores[inv] = (test @ reference.T) @ alpha[base]

    replay = np.asarray(cache["restore"])
    if replay.shape != (4, replay_rows, width):
        raise ValueError("Expected original, correction, withdrawal and reapplication")
    normalized, restore_norm = _unit(replay)
    restore_scores = np.stack([(run @ reference.T) @ alpha[base] for run in normalized])
    raw = {
        "trainLabels": y,
        "rowNorm": row_norm,
        "alpha": alpha,
        "scores": scores,
        "restoreNorm": restore_norm,
        "restoreScores": restore_scores,
    }
    if not all(np.isfinite(a).all() for a in raw.values()):
        raise ArithmeticError("Invalid kernel model or output")
    proof = _proof(
        replay,
        restore_scores,
        cache["internal"][n : n + replay_rows],
        scores[base, :replay_rows],
    )
    predictions = {
        arm: {"bits": _bits(s > 0), "ask": _bits(np.abs(s) < 0.25)}
        for arm, s in zip(ARMS, scores, strict=True)
    }
    return predictions, raw, proof


def fit(
    cache: dict, training: dict
) -> tuple[dict, dict[str, np.ndarray], dict[str, bool]]:
    """Return private predictions, local numeric artifacts in ARMS order, and gates.

    rowNorm records the pre-normalization lengths. Interaction is a mean of
    four normalized kernels with no further normalization (unit divisor).
    """
    return _fit(cache, training, 512, 6144, 1024, 8)
