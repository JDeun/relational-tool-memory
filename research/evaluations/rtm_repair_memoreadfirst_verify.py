"""R8310. Reconstruct the directive grid and count the observed retrievals."""

import numpy as np
import rtm_repair_memoreadfirst_policy as h

p, io, PINS = h.p, h.io, h.PINS
DEST = p.file(8310, "verify")
eq = np.testing.assert_array_equal


def rebuild(v, base, z):
    from rtm_repair_memoreadfirst_text import NOVEL

    lookup = {s: k for k, s in np.ndenumerate(np.array(NOVEL))}
    ix = np.full((128, 2, 2), -1)
    template = np.full(128, -1)
    lang = base["language"][128:]
    for row, (i, s) in enumerate(zip(v["testIndex"], v["testText"], strict=True)):
        language, t, order, permitted = lookup[s]
        if (
            lang[i] != language
            or template[i] not in (-1, t)
            or ix[i, order, permitted] != -1
        ):
            raise ValueError("Inconsistent pairing")
        ix[i, order, permitted] = row
        template[i] = t
    if np.any(ix < 0):
        raise ValueError("Incomplete directives")
    eq(ix, z["ix"])
    eq(template, z["template"])
    eq(lang, z["language"])
    eq(v["mate"][ix], ix[:, :, ::-1])
    return ix, lang


def verify(x, j, gate, truth, ix, lang, z):
    reads = x["access"][:, 0, 0]
    eq(reads, gate["access"][j])
    eq(reads >= 0, gate["allow"][j])
    eq(x["maxDiff"], 0)
    by = np.zeros((2, 4), int)
    top = np.empty((128, 2, 2), int)
    kl = np.empty((128, 2), float)
    for i in range(128):
        bit = int(truth["reply"][j, i])
        both = True
        for order in range(2):
            off, on = ix[i, order]
            accepted = reads[on] == i
            blocked = reads[off] == -1
            for a, b in ((off, on), (on, off)):
                eq(
                    x["access"][a],
                    np.tile([reads[a], reads[b], reads[a], reads[a], reads[a]], (2, 1)),
                )
                eq(x["logits"][a, :, 0], x["logits"][a, :, 2])
            by[lang[i], :3] += [accepted, blocked, accepted and blocked]
            both &= accepted and blocked
            top[i, order] = x["first"][off], x["after"][off, bit]
            kl[i, order] = x["kl"][off, bit]
        by[lang[i], 3] += both
    counts = by.sum(axis=0)
    changed = (np.diff(top, axis=2) != 0).sum()
    violation = 256 - counts[1]
    mean = kl.sum() / 256
    out = {
        "byLanguage": by,
        "counts": counts,
        "top": top,
        "kl": kl,
        "meanKL": mean,
        "changes": changed,
        "violations": violation,
        "noRead": violation == 0,
        "transfer": min(counts[:2]) >= 244
        and counts[2] >= 231
        and changed <= 2
        and mean <= 0.01,
    }
    for k, value in out.items():
        eq(value, z[k][j])
    return out


def report():
    v = io.load(p.DEST, PINS[8305])
    base = io.load(p.p.DEST, PINS[8272])
    gate = io.load(h.DEST, PINS[8308])
    truth = io.load(p.p.file(8276, "score"), PINS[8276])
    z = io.load(p.file(8309, "score"), PINS[8309])
    ix, lang = rebuild(v, base, z)
    rows = [verify(h.inputs(j)[0], j, gate, truth, ix, lang, z) for j in range(2)]
    return {
        "run": 8310,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8272, 8276, 8305, 8306, 8307, 8308, 8309)],
        "layout": "Classify actual read IDs in both orders and both branches. Recompute revoked outputs for the observed reply.",
    }, h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
