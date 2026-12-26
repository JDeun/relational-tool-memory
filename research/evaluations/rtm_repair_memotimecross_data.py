"""R8314. Independent referents and directives, matched for marginal exposures."""

import numpy as np
import rtm_repair_memobindroles_data as old
import rtm_repair_memoreadfirst_data as earlier

p, io, PINS, MODELS = old.p, old.io, old.PINS, old.MODELS
REG = "6b481f112a533314bb2926f4ebce8657da31a19d"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotimecross-{label}.json"


DEST = file(8314, "data")


def grid(module):
    from rtm_repair_memoreadfirst_text import _cross

    a, b = np.array(module.NOUNS), np.array(module.VERBS)
    if (
        a.shape != (2, 8, 2)
        or b.shape != a.shape
        or any(s.count("{}") != 1 for s in b.flat)
    ):
        raise ValueError("Expected two languages, eight pairs per axis")
    data = np.array(
        [
            [_cross(*subject, *verb) for subject in nouns for verb in actions]
            for nouns, actions in zip(a, b, strict=True)
        ]
    )
    old.validate(data, 64)
    return data


def pair(table, group, seed):
    rng = np.random.default_rng(seed)
    cells = rng.permutation(64)[group % 64]
    idx, permutation = divmod(rng.permutation(512), 4)
    order, mode = divmod(permutation, 2)
    offsets = group[idx] // 64
    labels = np.column_stack((1 - 2 * order, 2 * (order ^ mode) - 1))
    aligned = 9 * (cells // 8)
    for lang in [0, 1]:
        selected = group // 64 == lang
        np.testing.assert_array_equal(np.sort(cells[selected]), np.arange(64))
        for key in (cells, aligned):
            for x in (key // 8, key % 8):
                np.testing.assert_array_equal(np.bincount(x[selected]), 8)
    return (
        idx,
        labels,
        table[offsets, cells[idx], order, mode],
        table[offsets, aligned[idx], order, mode],
    )


def report():
    import rtm_repair_memotimecross_evaltext as test
    import rtm_repair_memotimecross_traintext as train

    def clauses(rows):
        return {old.words(c) for s in rows for c in s.split(". ")}

    tr, te = grid(train), grid(test)
    x = io.load(old.DEST, PINS[8293])
    y = io.load(earlier.DEST, PINS[8305])
    for prior in (tr.flat, x["trainText"], x["testText"], y["testText"]):
        if clauses(te.flat) & clauses(prior):
            raise ValueError("Reused evaluation clause")
    source = io.load(p.old.old.DEST, PINS[8167])
    base = io.load(p.DEST, PINS[8272])
    order, _ = p.pairs(source)
    ids = np.r_[np.arange(128), order]
    g = 8 * source["group"][ids] + source["kind"][ids]
    np.testing.assert_array_equal(g // 64, base["language"])
    a, labels, crossed, matched = pair(tr, g[:128], 831401)
    b, _, text, _ = pair(te, g[128:], 831402)
    return {
        "run": 8314,
        "registration": REG,
        "sources": [PINS[n] for n in (8167, 8272, 8293, 8305)],
        "seeds": [831401, 831402],
        "layout": "Balanced training grid and diagonal, same requests and labels. Shuffled new grid, no test roles.",
    }, {
        "trainIndex": a,
        "labels": labels,
        "trainText": crossed,
        "matchedText": matched,
        "testIndex": b,
        "testText": text,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
