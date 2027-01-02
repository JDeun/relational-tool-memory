"""R7890. Recount key collisions, clean votes and the earlier zero-key diagnostic."""

from collections import Counter

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values


def _ceiling(first, second):
    # A conflicting key implicates every occurrence, including the majority.
    total = first + second
    blank = sum(n for key, n in total.items() if not any(key))
    conflict = sum(total[key] for key in first.keys() & second.keys())
    best = sum((first | second).values())
    return blank, conflict, best


def _clean(keys, votes):
    keys = _values(keys, (64, 2, 2, 2, 2, 3, 57))
    votes = np.asarray(votes)
    if (
        votes.shape != (2, 64, 2, 2, 2, 17)
        or votes.dtype.kind != "i"
        or not np.isin(votes, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid votes")
    old = (Counter(), Counter())
    full = (Counter(), Counter())
    correct = np.zeros((2, 2, 17))
    for tool, order, truth in np.ndindex(64, 2, 2):
        key = keys[tool, order, truth, truth, 0]
        prefix = tuple(key[:, :19].flat)
        old[truth][prefix] += 1
        full[truth][tuple(key.flat)] += 1
        vote = votes[:, tool, order, truth, truth]
        correct[:, int(any(prefix))] += (1 + (1 - 2 * truth) * vote) / 2
    return np.array([_ceiling(*old), _ceiling(*full)]), correct


def _diagnostic(index, raw):
    index = np.asarray(index)
    if (
        index.shape != (36,)
        or index.dtype.kind not in "iu"
        or len(np.unique(index)) != 36
        or len(raw) != 2
    ):
        raise ValueError("Expected 18 distinct diagnostic pairs and two models")
    # Match presentations by their original panel coordinates.
    order = index.argsort()
    pairs = index[order].reshape(18, 2)
    _, _, earlier, later, display = np.unravel_index(pairs[:, 0], (64, 2, 2, 2, 2))
    if (
        display.any()
        or (earlier != later).any()
        or (pairs[:, 1] != pairs[:, 0] + 1).any()
    ):
        raise ValueError("Unpaired or inconsistent diagnostic records")
    correct = np.empty((2, 13))
    written = np.empty(2, dtype=np.int64)
    for model, r in enumerate(raw):
        logits = _values(r["diagLogits"], (36, 13, 2))[order]
        norm = _values(r["diagNorm"], (36,))
        if (norm < 0).any():
            raise ValueError("Negative write norm")
        written[model] = np.count_nonzero(norm > 0)
        gap = logits[..., 0] - logits[..., 1]
        margin = (gap[::2] - gap[1::2]) / 2
        signed = margin * (1 - 2 * earlier[:, None])
        correct[model] = (signed > 1e-12).sum(0) + (abs(signed) <= 1e-12).sum(0) / 2
    return correct, written


def verify(d, raw, z, y):
    ceilings, correct = _clean(d["testKey"], z["vote"])
    diagnostic, written = _diagnostic(d["diagIndex"], raw)
    result = {
        "ceilings": ceilings,
        "correct": correct,
        "diagnostic": diagnostic,
        "written": written,
    }
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoprecisezero_policy as p

    sources = (7882, 7883, 7884, 7885, 7889)
    d, q, g, z = (
        p.io.load(p.src.file(n, label), p.PINS[n])
        for n, label in enumerate(("data", "qwen", "gemma", "policy"), 7882)
    )
    y = p.io.load(p.file(7889, "score"), p.PINS[7889])
    result = verify(d, (q, g), z, y)
    meta = {
        "run": 7890,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Count exact keys separately by true version, score clean votes by old key status and pair both displays of the earlier zero-key cases.",
    }
    if save:
        p.io.save(p.file(7890, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
