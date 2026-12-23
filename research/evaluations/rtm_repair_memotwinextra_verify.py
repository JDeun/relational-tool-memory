"""R8346. Independently replay conditional gaps, allocations and complete wins."""

import numpy as np
import rtm_repair_memotwinextra_policy as p
from rtm_repair_memotwinextra_check import check

h, io, PINS = p.h, p.io, p.PINS
DEST = p.file(8346, "verify")
eq = np.testing.assert_array_equal


def verify(gate, text, a, z, result, j):
    """Reconstruct each first-reply gap from the two surviving rules."""
    rules = h.table()
    margin = np.empty((128, 2, 4), dtype=np.float64)
    one = np.empty((128, 5), dtype=bool)
    two = np.empty_like(one)
    fixed = np.empty_like(one)
    eq(np.take(text["actions"][j], [0, 6, 7, 8, 9], axis=-1), a["one"][j])
    eq(gate["two"][j], a["two"][j, ..., 0])
    for i in range(128):
        states = gate["states"][i]
        eq(np.sort(states), np.arange(8))
        probe = gate["treechoice"][i]
        kept = np.flatnonzero(states != probe)
        eq(z["keep"][i], states != probe)
        eq(a["row"][j, i], kept[0])
        scores = text["scores"][j, i, kept[0], :4]
        for bit in (0, 1):
            candidates = np.flatnonzero(gate["treeone"][i, bit])
            eq(len(candidates), 2)
            eq(rules[candidates, probe], bit)
            left, right = candidates
            margin[i, bit] = np.abs(scores[:, left] - scores[:, right])
            question = gate["treefollow"][i, bit]
            for answer in (0, 1):
                eligible = candidates[rules[candidates, question] == answer]
                eq(len(eligible), 1)
                prediction = rules[eligible[0], states]
                eq(
                    a["two"][j, i, bit, answer, :, 1:],
                    np.tile(prediction[:, None], (1, 4)),
                )

        first, second = int(z["reply"][i]), int(z["second"][i])
        follow = gate["treefollow"][i, first]
        target = z["target"][i]
        eq(target[states == probe], first)
        eq(target[states == follow], second)
        remain = kept[states[kept] != follow]
        eq(len(remain), 6)
        eq(z["remain"][i], (states != probe) & (states != follow))
        before = a["one"][j, i, first]
        after = a["two"][j, i, first, second]
        one[i] = (before[kept] == target[kept, None]).all(axis=0)
        two[i] = (after[remain] == target[remain, None]).all(axis=0)
        fixed[i] = (after[kept] == target[kept, None]).all(axis=0)

    eq(margin, a["margin"][j])
    rows = np.arange(128)
    gaps = margin[rows, z["reply"]]
    selected = np.zeros((128, 5), dtype=bool)
    for k, column in enumerate((0, 0, 1, 2, 3)):
        key = -gaps[:, column] if k == 1 else gaps[:, column]
        selected[np.lexsort((rows, key))[:32], k] = True
    eq(selected, result["selected"][j])
    eq(one, result["one"][j])
    eq(two, result["two"][j])
    names = ("counts", "delta", "interval", "improved", "internal")
    stats = check(gaps, one, two, z["group"], {k: result[k][j] for k in names})
    same = check(
        gaps,
        one,
        fixed,
        z["group"],
        {k: result["fixed" + k.capitalize()][j] for k in names},
    )
    return {
        "counts": stats["counts"],
        "fixedCounts": same["counts"],
        "selected": selected,
        "delta": stats["delta"],
        "interval": stats["interval"],
    }


def report():
    gate = io.load(h.DEST, PINS[8335])
    z = io.load(h.p.file(8336, "score"), PINS[8336])
    text = io.load(p.text.DEST, PINS[8338])
    a = io.load(p.DEST, PINS[8344])
    result = io.load(p.file(8345, "score"), PINS[8345])
    return {
        "run": 8346,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8335, 8336, 8338, 8344, 8345)],
        "layout": "Recover both first-reply gaps, the second-check budget and paired contrasts on six versus seven rows.",
    }, h.stack([verify(gate, text, a, z, result, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
