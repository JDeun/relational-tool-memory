"""R8361. Reconstruct both response trees, allocations and paired intervals."""

import numpy as np
import rtm_repair_memostill_check as check
import rtm_repair_memostillbudget_policy as p
from rtm_repair_memopair_support import table

io, PINS = p.io, p.PINS
DEST = p.file(8361, "verify")
eq = np.testing.assert_array_equal


def _branches(gate, j):
    rules = table()
    states = gate["states"]
    eq(np.sort(states, axis=1), np.tile(np.arange(8), (256, 1)))
    first_answers = rules[:, gate["choice"]].T
    follow = gate["follow"]
    scores = gate["scores"][j]
    rows = np.arange(256)
    gap = np.empty((256, 2, 3), dtype=np.float64)
    one = np.empty((256, 2, 8, 4), dtype=bool)
    two = np.empty((256, 2, 2, 8, 4), dtype=bool)
    for bit in (0, 1):
        eligible = gate["support"] & (first_answers == bit)
        eq(eligible, gate["one"][:, bit])
        eq(eligible.sum(axis=1), 2)
        low, high = np.nonzero(eligible)[1].reshape(256, 2).T
        a, b = scores[rows, :, low], scores[rows, :, high]
        gap[:, bit] = np.abs(a - b)
        best = np.where(a >= b, low[:, None], high[:, None])
        other = np.where(best[:, 0] == low, high, low)
        eq(gate["slot"][j, :, bit, :2], np.column_stack((best[:, 0], other)))
        one[:, bit, :, 0] = gate["writes"][j, :, bit, 0]
        for reader in range(3):
            one[:, bit, :, reader + 1] = rules[best[:, reader, None], states]

        second_answers = rules[:, follow[:, bit]].T
        for answer in (0, 1):
            resolved = eligible & (second_answers == answer)
            eq(resolved.sum(axis=1), 1)
            rule = np.nonzero(resolved)[1]
            eq(gate["resolved"][:, bit, answer], rule)
            use_other = (rule == other).astype(int)
            two[:, bit, answer, :, 0] = gate["writes"][j, rows, bit, use_other]
            two[:, bit, answer, :, 1:] = rules[rule[:, None], states][..., None]
    eq(one, np.take(gate["actions"][j], [0, 6, 7, 8], axis=-1))
    return gap, one, two


def verify(gate, z, a, result, j):
    gap, before, after = _branches(gate, j)
    for key, values in (("gap", gap), ("one", before), ("two", after)):
        eq(a[key][j], values)

    rows = np.arange(256)
    keep = gate["states"] != gate["choice"][:, None]
    eq(z["keep"], keep)
    target = z["target"]
    first = target[~keep].astype(int)
    eq(z["reply"], first)
    follow = gate["follow"][rows, first]
    second = target[gate["states"] == follow[:, None]].astype(int)
    eq(z["second"], second)
    gap = gap[rows, first]
    selected = np.zeros((256, 4), dtype=bool)
    for k, scores in enumerate((gap[:, 0], -gap[:, 0], gap[:, 1], gap[:, 2])):
        selected[np.lexsort((rows, scores))[:64], k] = True
    eq(result["selected"][j], selected)

    def joint(actions):
        wrong = actions[keep] != target[keep, None]
        return ~wrong.reshape(256, 7, 4).any(axis=1)

    one = joint(before[rows, first])
    two = joint(after[rows, first, second])
    eq(result["one"][j], one)
    eq(result["two"][j], two)
    names = ("counts", "delta", "interval", "improved", "combined", "internal")
    stats = check.budget(
        gap, one, two, z["group"], {key: result[key][j] for key in names}
    )

    def wins(k, reader):
        return np.where(selected[:, k], two[:, reader], one[:, reader]).sum()

    eq(
        stats["counts"],
        [
            wins(0, 0),
            0.75 * one[:, 0].sum() + 0.25 * two[:, 0].sum(),
            wins(1, 0),
            wins(2, 0),
            wins(3, 0),
            wins(0, 1),
            wins(2, 2),
            wins(3, 3),
        ],
    )
    return {"selected": selected, **stats}


def report():
    gate = io.load(p.h.DEST, PINS[8353])
    z = io.load(p.h.p.file(8354, "score"), PINS[8354])
    a = io.load(p.DEST, PINS[8359])
    result = io.load(p.file(8360, "score"), PINS[8360])
    return {
        "run": 8361,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8353, 8354, 8359, 8360)],
        "layout": "Rebuild each pair of surviving rules, verify actual writes and seven-row success, and replay all 64-check allocations.",
    }, p.stack([verify(gate, z, a, result, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
