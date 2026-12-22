"""R8259. Verify one changed history and one clean history before comparing decisions."""

import numpy as np
import rtm_repair_memodiscount_data as p
import rtm_repair_memodiscount_en as en
import rtm_repair_memodiscount_ko as ko
from rtm_repair_memodiscount_check import check
from rtm_repair_memodispute_verify import panel, select
from rtm_repair_memosplit_verify import audit

io, PINS = p.io, p.PINS
DEST = p.file(8259, "verify")


def rules(scores, states):
    # Read the signs and axes directly from each chosen rule number.
    ids = scores.argmax(axis=-1)
    axis = ids // 2
    st = states[:, None, :, None]
    a = (st & 2) > 0
    b = (st & 1) > 0
    true = np.select([axis == 0, axis == 1, axis == 2], [st >= 4, a, b], default=a == b)
    return true == (ids % 2 == 1)


def report():
    d = io.load(p.DEST, PINS[8254])
    h = io.load(p.file(8257, "policy"), PINS[8257])
    z = io.load(p.file(8258, "score"), PINS[8258])
    eq = np.testing.assert_array_equal
    for j, name in enumerate(p.MODELS):
        x = io.load(p.file(8255 + j, name), PINS[8255 + j])
        audit(d, dict(x, logits=x["logits"][:, :, :9]), h, j)
        scores = x["scores"].reshape(128, 8, 2, 14, 8).transpose(0, 2, 1, 3, 4)
        eq(scores, h["scores"][j])
        eq(rules(scores, h["states"][j]), h["topRule"][j])
        eq(
            x["logits"][:, :, 9:]
            .argmax(-1)
            .reshape(128, 8, 2, 5)
            .transpose(0, 2, 1, 3),
            h["extra"][j],
        )
    g, k, t = panel(d, en, ko)
    keep, reply, a = select(h, t)
    for key, value in (
        ("target", t),
        ("group", g),
        ("kind", k),
        ("keep", keep),
        ("reply", reply),
    ):
        eq(value, z[key])
    argmax = np.where(
        reply[..., None] == 1, h["topRule"][:, :, 1, :, 0], h["topRule"][:, :, 0, :, 0]
    )
    r = check(
        np.concatenate((a, argmax[..., None]), -1),
        t.astype(int),
        keep,
        g,
        h["restored"],
        h["general"],
        z,
    )
    r["generalChanges"] = np.count_nonzero(np.diff(h["top"], axis=-1), axis=(1, 2))
    r["generalKL"] = np.array([sum(v) / len(v) for v in h["kl"]])
    r["preserved"] = (r["generalChanges"] <= 1) & (r["generalKL"] <= 0.01)
    for key in ("generalChanges", "generalKL", "preserved"):
        np.testing.assert_allclose(r[key], z[key], rtol=0, atol=1e-12)
    return {
        "run": 8259,
        "registration": p.REG,
        "sources": [PINS[n] for n in range(8254, 8259)],
        "layout": "Wordings determine the independent truth table. Validate masks, top rules, raw logits, shared diagnostic, 24 direct readers and paired results.",
    }, r


if __name__ == "__main__":
    io.save(DEST, *report())
