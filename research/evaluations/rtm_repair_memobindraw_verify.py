"""R8301. Reconstruct text decisions, queried action and paired maxima."""

import numpy as np
import rtm_repair_memobindraw_policy as p
from rtm_repair_memobindraw_check import check
from rtm_repair_memobindraw_lexical import lexical
from rtm_repair_memobindraw_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8301, "verify")


def report():
    v = io.load(p.p.DEST, PINS[8293])
    gate = io.load(p.h.DEST, PINS[8296])
    h = io.load(p.DEST, PINS[8299])
    z = io.load(p.file(8300, "score"), PINS[8300])
    info = io.load(p.p.file(8297, "score"), PINS[8297])
    action = io.load(p.p.p.file(8275, "policy"), PINS[8275])
    truth = io.load(p.p.p.file(8276, "score"), PINS[8276])
    raw = replay(v["trainText"], v["labels"], v["testText"])
    np.testing.assert_allclose(raw, h["score"], atol=1e-9, rtol=0)
    eq = np.testing.assert_array_equal
    lex = np.array([lexical(str(s)) for s in v["testText"]])
    eq(lex, h["lex"])
    eq((lex == 0).sum(), z["abstain"])
    choices = np.column_stack(((raw[..., 0] * raw[..., 1]) > 0, lex == 1))
    eq(choices, h["raw"])
    rows = []
    for j in range(2):
        flags = np.column_stack(
            (gate["allow"][j, :, 0], choices & gate["scope"][j, :512, None])
        )
        eq(flags, h["allow"][j])
        direct = []
        for i, reply in enumerate(truth["reply"][j]):
            pos = np.flatnonzero(truth["keep"][j, i])[0]
            eq(h["row"][j, i], pos)
            a = action["actions"][j, i, :, pos, 10:21]
            eq(h["actions"][j, i], a)
            direct.append(a[reply])
        out = check(
            flags[info["ix"]],
            info["active"][j],
            np.array(direct),
            info["target"][j],
            info["template"],
            {k: a[j] for k, a in z.items() if k != "abstain"},
        )
        out["internal"] = info["passed"][j] & out["passes"].all()
        eq(out["internal"], z["internal"][j])
        rows.append(out)
    return {
        "run": 8301,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8275, 8276, 8293, 8296, 8297, 8299, 8300)],
        "layout": "Independent text feature Gram matrices, active row and paired direct maxima.",
    }, p.h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
