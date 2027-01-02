"""R8319. Check independent clause order, both languages and raw read IDs."""

import numpy as np
import rtm_repair_memotimecross_policy as h
from rtm_repair_memotimecross_check import check_gate

p, io, PINS = h.p, h.io, h.PINS
DEST = p.file(8319, "verify")
eq = np.testing.assert_array_equal


def rebuild(v, base, z):
    import rtm_repair_memotimecross_evaltext as test
    import rtm_repair_memotimecross_traintext as train

    def dictionary(m):
        return {
            fmt.format(noun): (lang, n, w, t, bit)
            for lang, n, w, t, bit in np.ndindex(2, 8, 8, 2, 2)
            for fmt, noun in [(m.VERBS[lang][w][bit], m.NOUNS[lang][n][t])]
        }

    def parse(s, lookup):
        left, right = s[:-1].split(". ")
        lang, n, w, t, bit = lookup[left]
        eq(lookup[right], (lang, n, w, 1 - t, 1 - bit))
        return lang, n, w, t, bit

    tr = dictionary(train)
    for j, key in enumerate(("trainText", "matchedText")):
        histogram = np.zeros((2, 8, 8, 2, 2), int)
        for a, s in enumerate(v[key]):
            lang, n, w, t, bit = parse(s, tr)
            eq(v["labels"][a], [1 - 2 * t, 2 * bit - 1])
            eq(lang, base["language"][v["trainIndex"][a]])
            histogram[lang, n, w, t, bit] += 1
        if not j:
            eq(histogram, 1)
        else:
            eq(
                histogram,
                np.broadcast_to(
                    8 * np.eye(8, dtype=int)[None, :, :, None, None], histogram.shape
                ),
            )
    ev = dictionary(test)
    ix = np.full((128, 2, 2), -1)
    for a, s in enumerate(v["testText"]):
        lang, n, w, t, bit = parse(s, ev)
        i = v["testIndex"][a]
        eq([lang, n, w], [z[key][i] for key in ("language", "noun", "verb")])
        eq(lang, base["language"][128 + i])
        ix[i, t, bit ^ t] = a
    for lang in (0, 1):
        active = z["language"] == lang
        eq(np.sort(8 * z["noun"][active] + z["verb"][active]), np.arange(64))
    eq(ix, z["ix"])
    return ix


def report():
    base = io.load(p.p.DEST, PINS[8272])
    v = io.load(p.DEST, PINS[8314])
    g = io.load(h.DEST, PINS[8317])
    z = io.load(p.file(8318, "score"), PINS[8318])
    truth = io.load(p.p.file(8276, "score"), PINS[8276])
    ix = rebuild(v, base, z)
    rows = []
    for j, name in enumerate(p.MODELS):
        x = io.load(p.file(8315 + j, name), PINS[8315 + j])
        inputs = [g["roles"][j].prod(-1), g["words"].prod(-1), g["quadratic"][j]]
        flags = (np.column_stack(inputs) > 0) & (x["cosine"][:, None] >= x["threshold"])
        eq(flags[:, 0], x["access"][:, 0] >= 0)
        eq(flags, g["allow"][j])
        top = np.empty((128, 2, 2), int)
        kl = np.empty((128, 2), float)
        for i, order in np.ndindex(128, 2):
            r = ix[i, order, 0]
            bit = int(truth["reply"][j, i])
            top[i, order] = x["first"][r], x["after"][r, bit]
            kl[i, order] = x["kl"][r, bit]
        eq(top, z["top"][j])
        eq(kl, z["kl"][j])
        rows.append(
            check_gate(
                flags[ix],
                z["noun"],
                z["verb"],
                top,
                kl,
                {k: y[j] for k, y in z.items() if len(y) == 2},
            )
        )
    return {
        "run": 8319,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8272, 8276, 8314, 8315, 8316, 8317, 8318)],
        "layout": "Decode each clause separately, verify training marginals and rebuild permission scores from the observed lookup IDs.",
    }, h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
