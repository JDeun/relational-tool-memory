"""R7468. Refit route readers and independently recount paired decisions."""

from collections import Counter, defaultdict

import numpy as np
from rtm_repair_apimemo_relation import compare
from rtm_repair_apimemo_verify import _check, _holm

_GATE = 1e-10
_SHAPE = (32, 4, 2, 2, 2)


def _ridge(kernel, cross):
    """Training rows alternate literal and function requests in canonical order."""
    n = len(kernel)
    target = np.tile([-1.0, 1.0], n // 2)
    weights = np.linalg.solve(kernel + 0.01 * np.eye(n), target)
    return cross @ weights


def _hidden(h):
    h = np.asarray(h)
    if (
        h.ndim != 3
        or h.shape[:2] != (2, 2048)
        or not h.shape[-1]
        or h.dtype.kind != "f"
        or not np.isfinite(h).all()
    ):
        raise ValueError("Invalid hidden-state capture")
    x = h.reshape(2, 1024, 2, -1).mean(2, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if (norm == 0).any():
        raise ValueError("Zero paired hidden state")
    train, test = x / norm
    # Check the two multiplication orders before comparing the frozen margins.
    gram = train @ train.T
    cross_first = _ridge(gram, test @ train.T)
    dual = np.linalg.solve(
        gram + np.eye(len(train)) * 0.01, np.resize([-1.0, 1.0], len(train))
    )
    weight_first = test @ (train.T @ dual)
    np.testing.assert_array_equal(cross_first > _GATE, weight_first > _GATE)
    np.testing.assert_allclose(cross_first, weight_first, atol=1e-10, rtol=0)
    return weight_first.reshape(_SHAPE)


def _grams(phrase):
    return Counter(
        phrase[start : start + size]
        for size in (2, 3, 4, 5)
        for start in range(len(phrase) - size + 1)
    )


def _char(phrases):
    phr = np.asarray(phrases)
    if phr.shape != (2, 4, 2, 2) or phr.dtype.kind != "U":
        raise ValueError("Expected train and test phrases in both languages")
    counts = [_grams(s) for s in phr.flat]
    # Include unseen test grams in the norms without adding them to training.
    length = np.sqrt([sum(n * n for n in row.values()) for row in counts])
    if (length == 0).any():
        raise ValueError("Empty character feature vector")
    dots = np.array(
        [
            [sum(v * x[k] for k, v in train.items()) for train in counts[:16]]
            for x in counts
        ],
        dtype=np.float64,
    )
    gram = dots / np.outer(length, length[:16])
    return _ridge(gram[:16], gram[16:]).reshape(4, 2, 2)


def _vote(gap):
    return np.where(abs(gap) <= 1e-12, 0, np.sign(gap)).astype(np.int8)


def _direct(runs):
    gaps = np.empty((32, 2))
    for item, (past, probe, query) in enumerate(runs):
        for key in (0, 1):
            gaps[item, key] = compare(
                past[0], past[key + 1], probe[0], probe[key + 1], *query
            )[2]
    return _vote(gaps)


def decisions(d, raw):
    """Reconstruct eight policies without using any held-out correctness labels."""
    if len(raw) != 2 or np.shape(d["runs"]) != (2, 32, 3, 3):
        raise ValueError("Expected two model captures and two API panels")
    direct = _direct(d["runs"][1])
    char = _char(d["phrases"])
    hidden = np.stack([_hidden(r["h"]) for r in raw])
    votes = np.empty((2, *_SHAPE, 2, 8), dtype=np.int8)
    for m, r in enumerate(raw):
        x = np.asarray(r["logits"])
        if (
            x.shape != (2, 3, 2048, 2)
            or x.dtype.kind != "f"
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid display logits")
        test = x[1].astype(np.float64).reshape(3, *_SHAPE, 2, 2)
        ab = test[..., 0] - test[..., 1]
        choice = _vote(ab[..., 0] - ab[..., 1])
        for row in np.ndindex(_SHAPE):
            item, style, lang, literal, route = row
            use = hidden[m][row] > _GATE
            lexical = char[style, lang, route] > _GATE
            off, first, second = choice[(slice(None), *row)]
            memory = (first, second)
            copy = 1 - 2 * literal
            dst = votes[m][row]
            dst[:, 0] = off
            dst[:, 1] = memory
            dst[:, 2] = memory if use else off
            dst[:, 3] = memory if lexical else off
            dst[:, 4] = memory if route else off
            dst[:, 5] = direct[item] if use else off
            dst[:, 6] = direct[item] if use else copy
            dst[:, 7] = direct[item] if route else copy
    return {"votes": votes, "hidden": hidden, "char": char}


def _two_sided(diff):
    """Exact count of sign assignments with at least the observed absolute sum."""
    totals = {0: 1}
    observed = abs(sum(map(int, diff)))
    for step in map(int, diff):
        updated = defaultdict(int)
        for total, count in totals.items():
            updated[total - step] += count
            updated[total + step] += count
        totals = updated
    return sum(n for total, n in totals.items() if abs(total) >= observed)


def _routing(z):
    accuracy = np.empty((3, 2))
    for lang in (0, 1):
        gates = [h[:, :, lang] for h in z["hidden"]] + [z["char"][:, lang]]
        for i, scores in enumerate(gates):
            use = scores > _GATE
            accuracy[i, lang] = ((~use[..., 0]).mean() + use[..., 1].mean()) / 2
    return accuracy


def rebuild(z):
    """Score literal and function requests using their separate target sources."""
    votes = np.asarray(z["votes"])
    if votes.shape != (2, *_SHAPE, 2, 8) or not np.isin(votes, (-1, 0, 1)).all():
        raise ValueError("Invalid canonical decisions")
    literal, route, world = np.indices((2, 2, 2))
    target = 1 - 2 * np.where(route, world, literal)
    right = votes == target[..., None]
    credit = np.where(votes == 0, 1, 2 * right)
    by_route = credit.sum((1, 2, 3, 4, 6)) / 2048
    scores = credit.sum((2, 3, 4, 5, 6))
    accuracy = scores.sum(1) / 4096

    initial = right[..., 0, :, 0].reshape(2, -1)
    retained = right[..., 0, :, 2].reshape(2, -1)
    preserve = np.array(
        [retained[i, row].mean() if row.any() else 0.0 for i, row in enumerate(initial)]
    )
    counts = np.array(
        [
            [_two_sided(model[:, 2] - model[:, control]) for control in (0, 1, 5)]
            for model in scores
        ],
        dtype=np.int64,
    )
    return {
        "accuracy": accuracy,
        "byRoute": by_route,
        "routing": _routing(z),
        "preserve": preserve,
        "adjusted": _holm(counts),
    }


def report():
    import rtm_repair_memoroute_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7463])
    raw = [
        io.load(src.file(n, name), pins[n])
        for n, name in ((7464, "qwen"), (7465, "gemma"))
    ]
    z = decisions(d, raw)
    y = rebuild(z)
    for n, label, expected in ((7466, "policy", z), (7467, "score", y)):
        saved = io.load(src.file(n, label), pins[n])
        _check({key: saved[key] for key in expected}, expected)
    return {
        "run": 7468,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7463, 7468)],
        "layout": "Reconstruct two dual ridge gates and eight paired choices. Verify routing, literal preservation, accuracies and six joint two-sided exact sign tests.",
    }, y


if __name__ == "__main__":
    import rtm_repair_memoroute_data as src

    src.io.save(src.file(7468, "verify"), *report())
