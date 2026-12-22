"""R8196. Rebuild the evidence, selected state, two response branches and gates."""

import numpy as np
import rtm_repair_memodispute_data as p
import rtm_repair_memodispute_en as en
import rtm_repair_memodispute_ko as ko
from rtm_repair_memodispute_check import check
from rtm_repair_memodispute_checkdirect import checkdirect
from rtm_repair_memodispute_replay import replay
from rtm_repair_memofollow_verify import direct_scores

io, PINS = p.io, p.PINS
DEST = p.file(8196, "verify")


def panel(d, english=en, korean=ko):
    lookup = {
        s: (j, k)
        for j, row in enumerate((*english.TEST, *korean.TEST))
        for k, s in enumerate(row)
    }
    group, kind = np.array([lookup[s] for s in d["conditions"][128:]]).T
    np.testing.assert_equal(group // 8, d["language"][128:])
    a, b, c, f, q = np.moveaxis(d["bits"][128:], -1, 0)
    main, partner = a != b, c != f
    conditions = (
        q == 1,
        q == 0,
        main,
        ~main,
        partner,
        ~partner,
        main == partner,
        main != partner,
    )
    target = np.array([conditions[k][i] for i, k in enumerate(kind)])
    return group, kind, target


def audit(d, x, h, j):
    args = x["emb"], d["bits"], d["train"]
    out = replay(*args)
    eq = np.testing.assert_array_equal
    for k, v in out.items():
        np.testing.assert_allclose(v, x[k], atol=1e-11, rtol=0)
    eq(out["states"], h["states"][j])
    eq(out["choice"], h["choice"][j])
    # R8172 returns one shared projection followed by the original eleven methods.
    independent = direct_scores(d, x["emb"], np.zeros((256, 4)))[..., 1:]
    margins = checkdirect(*args, out["choice"], out["coeff"], independent)
    np.testing.assert_allclose(margins, h["margins"][j, ..., 9:], rtol=0, atol=1e-10)
    eq(margins > 0, h["actions"][j, ..., 9:])
    raw = x["logits"].reshape(128, 8, 2, 9, 2).transpose(0, 2, 1, 3, 4)
    eq(raw.argmax(-1), h["actions"][j, ..., :9])
    eq(raw[..., 1].astype(float) - raw[..., 0], h["margins"][j, ..., :9])
    eq(np.all(raw[..., 0, :] == raw[..., 5, :]), h["restored"][j])
    eq(np.all(x["generalMax"] == 0), h["general"][j])


def select(h, t):
    keep = np.ones((2, 128, 8), bool)
    result = np.empty((2, 128, 8, 34), bool)
    reply = np.empty((2, 128), int)
    for j, i in np.ndindex(2, 128):
        where = h["states"][j, i].tolist().index(h["choice"][j, i])
        keep[j, i, where] = False
        y = int(t[i, where])
        reply[j, i] = y
        result[j, i, :, :33] = h["actions"][j, i, y]
        result[j, i, :, 33] = h["actions"][j, i, 1 - y, :, 0]
    return keep, reply, result


def report():
    d = io.load(p.DEST, PINS[8191])
    h = io.load(p.file(8194, "policy"), PINS[8194])
    z = io.load(p.file(8195, "score"), PINS[8195])
    for j, name in enumerate(p.MODELS):
        audit(d, io.load(p.file(8192 + j, name), PINS[8192 + j]), h, j)
    group, kind, t = panel(d)
    keep, reply, actions = select(h, t)
    for k, v in {
        "group": group,
        "kind": kind,
        "target": t,
        "keep": keep,
        "reply": reply,
    }.items():
        np.testing.assert_equal(v, z[k])
    return {
        "run": 8196,
        "registration": p.REG,
        "sources": [PINS[n] for n in range(8191, 8196)],
        "layout": "Rebuilt actions, removed the inspected state before any comparison and reselected the strongest direct reader on each draw.",
    }, check(actions, t, keep, group, h["restored"], h["general"], z)


if __name__ == "__main__":
    io.save(DEST, *report())
