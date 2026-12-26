"""R7526. Independently replay the frozen name gate, readings and paired tests."""

import numpy as np
import rtm_repair_memoabstain_verify as abstain
import rtm_repair_memobranch_verify as branch
from rtm_repair_apimemo_verify import _check

_SHAPE = (32, 2, 2, 2, 2, 2)


def decisions(d, raw):
    slope = np.asarray(d["slope"], dtype=np.float64)
    if (
        len(raw) != 2
        or slope.shape != (2, 2)
        or not np.isfinite(slope).all()
        or np.any((slope < 0) | (slope > 16))
        or not np.array_equal(d["styles"], np.tile(np.arange(16), 2))
    ):
        raise ValueError("Expected paired styles and frozen language slopes")
    owner = branch._headers(d)
    query = np.stack([branch._gap(r, "name", (32, 2, 2, 2, 2)) for r in raw])
    named = np.where(owner[None, ..., None], -query[..., None, :], query[..., None, :])
    prob = abstain._sigmoid(named * slope[:, None, :, None, None])
    use = 0.75 * prob > 0.5
    follow = (query[..., None, :] < -1e-12) == owner[None, ..., None]

    new, old = (branch._cosine(d[key]) for key in ("testPhi", "oldPhi"))
    paths = np.empty((2, *_SHAPE, 16), dtype=np.int8)
    for model, record in enumerate(raw):
        gap = branch._gap(record, "logits", (13, 2, 1024, 2))
        for world in range(2):
            g = gap[:, world]
            # Rows are item, language, declared alias, requested alias, slip.
            out = np.empty((512, 16), dtype=np.int8)
            for path, read in enumerate(
                (1, 0, 2, 3, 4, None, None, None, 1, 1, 5, 6, 7, 8, 9, 10)
            ):
                if read is None:
                    out[:, path] = np.repeat((old if path == 6 else new)[:, world], 16)
                else:
                    offset = 0 if path in (1, 4, 9) else g[0]
                    out[:, path] = branch._vote(g[read] - offset)
            paths[model, ..., world, :] = out.reshape(*_SHAPE[:-1], 16)
    receipt = np.array([1, -1], dtype=np.int8)[:, None, None]
    votes = np.where(use[..., None, None, None], paths, receipt)
    return {"use": use, "follow": follow, "prob": prob, "paths": paths, "votes": votes}


def _tail(delta):
    """Count each attainable signed sum, retaining multiplicity even at zero."""
    counts = {0: 1}
    for value in delta:
        step = int(value)
        combined = {}
        for previous, count in counts.items():
            for total in (previous + step, previous - step):
                combined[total] = combined.get(total, 0) + count
        counts = combined
    threshold = abs(sum(delta))
    return sum(n for score, n in counts.items() if abs(score) >= threshold) / (
        2 ** len(delta)
    )


def _paired(delta):
    # Compare every routed control to the same routed internal predictor.
    # Consecutive halves of the panel use the same sixteen bilingual styles.
    by_language = delta.sum(axis=1)
    total = by_language.sum(axis=1)
    style = (delta[:, :16] + delta[:, 16:]).sum(axis=2)
    p = np.empty((2, 6), dtype=float)
    for model, control in np.ndindex(p.shape):
        p[model, control] = _tail(style[model, :, control])
    adjusted = np.empty_like(p)
    # At equal probabilities take the largest Holm factor for the tie.
    for value in np.unique(p):
        adjusted[p == value] = min(
            1.0,
            max(t * np.count_nonzero(p >= t) for t in p[p <= value]),
        )
    return {
        "gains": total / 2048,
        "p": p,
        "adjusted": adjusted,
        "passed": (100 * total >= 2 * 2048)
        & (by_language > 0).all(axis=1)
        & (adjusted <= 0.05),
    }


def recount(z):
    read = z["paths"][..., [0, 4, 5]]
    result = abstain.rebuild({**z, "read": read})
    correct = np.zeros((2, 2), dtype=np.int64)
    expected = np.zeros((2, 2))
    function = np.zeros((2, 16), dtype=np.int64)
    delta = np.zeros((2, 32, 2, 6), dtype=np.int64)
    for lang, mapping, request in np.ndindex(2, 2, 2):
        route = (slice(None), slice(None), lang, mapping, request)
        active = z["use"][route]
        expected[:, lang] += np.where(active, z["prob"][route], 0).sum(1)
        if mapping == request:
            correct[:, lang] += active.sum(1)
        for s, w in np.ndindex(2, 2):
            key = (*route, s, w)
            sign = 1 - 2 * (w if mapping == request else s)
            if mapping == request:
                function += (1 + sign * z["paths"][key]).sum(axis=1)
            vote = z["votes"][key]
            controls = np.empty((2, 32, 6), dtype=np.int8)
            controls[..., :5] = vote[..., 1:6]
            controls[..., 5] = 1 - 2 * s
            delta[:, :, lang] += sign * (vote[..., :1] - controls)
    language = result["language"]
    return {
        **result,
        "correctCount": correct,
        "predictedCount": expected,
        "pointsOverCopy": (language[..., 0] - language[..., 1]) * 512,
        "function": function / 1024,
        **_paired(delta),
    }


def verify(d, raw, z, y):
    fresh = decisions(d, raw)
    _check({k: z[k] for k in fresh}, fresh)
    scores = recount(fresh)
    _check({k: y[k] for k in scores}, scores)
    return scores


def report():
    import rtm_repair_memofrozen_data as src

    def load(n, label):
        return src.io.load(src.file(n, label), src.PINS[n])

    data = src.io.load(src.DEST, src.PINS[7521])
    raw = [load(7522, "qwen"), load(7523, "gemma")]
    return {
        "run": 7526,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in range(7521, 7526)],
        "layout": "Recover signed readings and source trust from frozen logits. Check language-matched abstention and count the exact signed sums for the twelve contrasts.",
    }, verify(data, raw, load(7524, "policy"), load(7525, "score"))


if __name__ == "__main__":
    import rtm_repair_memofrozen_data as src

    src.io.save(src.file(7526, "verify"), *report())
