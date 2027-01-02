"""R8810. Remove a fixed per-digit preference from a single cache read."""

import numpy as np
import rtm_repair_memodayfactor_data as factor
import rtm_repair_memodayoffset_data as data
import rtm_repair_memodayonestate_data as onestate

_HEAD = np.array([0, 1, 1, 2, 2, 1, 1])
_SOURCES = (8778, 8780, 8781, 8803, 8805, 8806)


def _sorted(pairs):
    if (
        pairs.dtype.kind not in "iu"
        or pairs.min() < 0
        or pairs.max() > 7
        or np.any(pairs[..., 0] == pairs[..., 1])
    ):
        raise ValueError("Expected two distinct zero-based digit candidates")
    return np.sort(pairs, axis=-1)


def fit(train, scores):
    """Minimum-norm digit offsets from training pairs and native A/B logits."""
    if train.shape != (len(train), 16, 2) or scores.shape != (len(train), 5, 16, 8):
        raise ValueError("Expected five training traces and sixteen offers per policy")
    allowed = _sorted(train)
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite training logits")
    low, high = allowed.reshape(-1, 2).T
    design = np.eye(8)[high] - np.eye(8)[low]
    pair = np.take_along_axis(scores, allowed[:, None], axis=-1)
    margin = pair[..., 1] - pair[..., 0]
    # The two assignments share the same off-state margin.
    shared = np.stack(
        (margin[:, 0], margin[:, 1:3].mean(1), margin[:, 3:5].mean(1)), axis=-1
    )
    return np.linalg.lstsq(design, shared.reshape(-1, 3), rcond=None)[0].T


def predict(scores, offsets, allowed):
    """Each row uses its own logits, a fixed offset vector and sorted offers."""
    if np.any(allowed[..., 0] >= allowed[..., 1]):
        raise ValueError("Candidates must be strictly increasing")
    corrected = np.asarray(scores, dtype=np.float64) - offsets
    if not np.isfinite(corrected).all():
        raise ValueError("Nonfinite corrected logits")
    pair = np.take_along_axis(corrected, allowed, axis=-1)
    return np.where(
        pair[..., 1] > pair[..., 0], allowed[..., 1], allowed[..., 0]
    ).astype(np.int64)


def cv_joint(train, scores):
    """Hold out each bilingual delivery family, keeping its 16 policies together."""
    counts = np.empty((2, 3, 4), dtype=np.int64)
    for family in range(4):
        test = np.arange(64) // 16 == family
        offsets = fit(train[~test], scores[~test])
        offers = train[test]
        allowed = _sorted(offers)[:, None]
        for method, correction in enumerate((0.0, offsets[_HEAD[:5], None, :])):
            pred = predict(scores[test], correction, allowed)
            for head, (a, b) in enumerate(((0, 0), (1, 2), (3, 4))):
                counts[method, head, family] = np.count_nonzero(
                    (pred[:, a] == offers[..., 0]) & (pred[:, b] == offers[..., 1])
                )
    return counts


def report():
    train = onestate.read(8778)["train"]
    future = factor.read(8803)["future"]
    if train.shape != (64, 16, 2) or future.shape != (64, 4, 2):
        raise ValueError("Unexpected delivery or locker panel")
    allowed = _sorted(future)[None, :, None]
    offsets, cv, pred = [], [], []
    for i in range(2):
        training = onestate.read(8780 + i)["trainScores"]
        offsets.append(fit(train, training))
        cv.append(cv_joint(train, training))
        scores = factor.read(8805 + i)["scores"]
        if scores.shape != (4, 64, 7, 4, 8):
            raise ValueError("Expected four cells and seven traces per policy")
        pred.append(predict(scores, offsets[i][_HEAD, None, :], allowed))
    return {
        "run": 8810,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in _SOURCES],
        "layout": (
            "R8778 train with R8780/81 trainScores only. R8803 sorted offers "
            "and R8805/06 scores for prediction. Pred axes cell, model, policy, "
            "arm, order. Offsets use model, off/internal/explicit, digit. "
            "cvJoint uses model, native/corrected, head, held-out bilingual family."
        ),
    }, {
        "pred": np.stack(pred, axis=1),
        "offsets": np.stack(offsets),
        "cvJoint": np.stack(cv),
    }


if __name__ == "__main__":
    data.io.save(data.file(8810, "policy"), *report())
