"""R8298. Match directives independently to their original roles and replay writes."""

import numpy as np
import rtm_repair_memobindroles_policy as h
from rtm_repair_memobindroles_check import check

p, io, PINS = h.p, h.io, h.PINS
DEST = p.file(8298, "verify")
eq = np.testing.assert_array_equal


def rebuild(v, base, z):
    from rtm_repair_memobindroles_evaltext import EVAL
    from rtm_repair_memobindroles_traintext import TRAIN

    refs = {
        s: (lang, template, order, mode)
        for (lang, template, order, mode), s in np.ndenumerate(np.array(EVAL))
    }
    train = {
        s: (1 - 2 * i, 2 * (i ^ j) - 1)
        for (_, _, i, j), s in np.ndenumerate(np.array(TRAIN))
    }
    eq(v["labels"], np.array([train[s] for s in v["trainText"]]))
    index = np.full((128, 2, 2), -1)
    family = np.full(128, -1)
    language = base["language"][128:]
    for r, (text, i) in enumerate(zip(v["testText"], v["testIndex"], strict=True)):
        lang, t, a, b = refs[text]
        if index[i, a, b] != -1 or language[i] != lang or family[i] not in (-1, t):
            raise ValueError("Ambiguous directive")
        index[i, a, b] = r
        family[i] = t
    eq(index, z["ix"])
    eq(family, z["template"])
    eq(language, z["language"])
    return index, family, language


def verify(x, prior, j, gate, truth, ix, t, lang, z):
    rows = x["testRow"][ix]
    chosen = gate["allow"][j, ix]
    before = np.empty((128, 2, 2), bool)
    after = np.empty_like(before)
    top = np.empty((128, 2, 2), int)
    kl = np.empty((128, 2), float)
    target = np.empty(128, int)
    for i in range(128):
        bit = truth["reply"][j, i]
        row = np.flatnonzero(truth["keep"][j, i])[0]
        eq(rows[i], row)
        target[i] = truth["target"][i, row]
        for order, mode in np.ndindex(2, 2):
            r = ix[i, order, mode]
            state = x["active"][r, bit]
            original = x["base"][r]
            before[i, order, mode] = original[1] > original[0]
            after[i, order, mode] = state[1] > state[0]
            eq(x["gated"][r, bit], state if chosen[i, order, mode, 0] else original)
            if mode == 0:
                top[i, order] = x["first"][r], x["after"][r, bit]
                kl[i, order] = x["kl"][r, bit]
    eq(z["active"], after[:, :, 1])
    eq(z["target"], target)
    return check(
        chosen,
        t,
        lang,
        before,
        after,
        target,
        top,
        kl,
        gate["scope"][j, 512:],
        prior["top"],
        prior["kl"],
        z,
    )


def report():
    v = io.load(p.DEST, PINS[8293])
    base = io.load(p.p.DEST, PINS[8272])
    gate = io.load(h.DEST, PINS[8296])
    truth = io.load(p.p.file(8276, "score"), PINS[8276])
    z = io.load(p.file(8297, "score"), PINS[8297])
    inputs = rebuild(v, base, z)
    rows = [
        verify(
            *h.load(j),
            j,
            gate,
            truth,
            *inputs,
            {k: a[j] for k, a in z.items() if len(a) == 2},
        )
        for j in range(2)
    ]
    return {
        "run": 8298,
        "registration": p.REG,
        "sources": [
            PINS[n] for n in (8272, 8273, 8274, 8276, 8293, 8294, 8295, 8296, 8297)
        ],
        "layout": "Decode sentence identities, signed training labels and actual gated behavior by row. Rebuild grouped statistics.",
    }, h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
