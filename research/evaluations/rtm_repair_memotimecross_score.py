"""R8318. Reopen the identities of the crossed evaluation clauses."""

import numpy as np
import rtm_repair_memotimecross_policy as h
from rtm_repair_memotimecross_metrics import metrics

p, io, PINS = h.p, h.io, h.PINS
DEST = p.file(8318, "score")
LOCK = "f634590901d5efbc80236c371f69c6c2477aec01f0b419602e4fd775a9c90da1"
ACTIONS = "8316431b6c2f216029323048f9ff75f49709bd40b68859c4d86743dced00eddd"
COMMIT = "92a239b6391c7138d8483c727177ee3fe03ba9fd"


def reveal(v):
    import rtm_repair_memotimecross_evaltext as test

    ref = {s: t for t, s in np.ndenumerate(p.grid(test))}
    lang, cell, order, mode = np.array([ref[s] for s in v["testText"]]).T
    key = 4 * v["testIndex"] + 2 * order + mode
    eq = np.testing.assert_array_equal
    eq(np.sort(key), np.arange(512))
    ix = np.argsort(key).reshape(128, 2, 2)
    for y in (lang, cell):
        eq(y[ix], np.broadcast_to(y[ix[:, 0, 0], None, None], ix.shape))
    lang = lang[ix[:, 0, 0]]
    cell = cell[ix[:, 0, 0]]
    eq(np.sort(64 * lang + cell), np.arange(128))
    return ix, lang, cell // 8, cell % 8


def report():
    import rtm_repair_memotimeact_policy as act

    if PINS[8317] != LOCK or PINS[8320] != ACTIONS:
        raise ValueError("Missing prediction lock")
    io.load(act.DEST, ACTIONS)
    v = io.load(p.DEST, PINS[8314])
    gate = io.load(h.DEST, LOCK)
    truth = io.load(p.p.file(8276, "score"), PINS[8276])
    ix, lang, noun, verb = reveal(v)
    np.testing.assert_array_equal(lang, truth["group"] // 8)
    rows = []
    for j in range(2):
        bit = truth["reply"][j, :, None]
        off = ix[:, :, 0]
        top = np.stack([gate["first"][j, off], gate["after"][j, off, bit]], axis=-1)
        kl = gate["kl"][j, off, bit]
        allow = gate["allow"][j, ix]
        np.testing.assert_array_equal(allow[..., 0], gate["read"][j, ix] >= 0)
        rows.append({**metrics(allow, noun, verb, top, kl), "top": top, "kl": kl})
    return {
        "run": 8318,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8276, 8314, 8317, 8320)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Evaluate the actual conditional write in revoked presentations. Count each directive once.",
    }, {**h.stack(rows), "ix": ix, "language": lang, "noun": noun, "verb": verb}


if __name__ == "__main__":
    io.save(DEST, *report())
