"""R8220. Reconstruct eight unscreened scores, independent decisions and active changes."""

import numpy as np
import rtm_repair_memosplit_data as p
import rtm_repair_memosplit_en as en
import rtm_repair_memosplit_ko as ko
from rtm_repair_memodispute_checkdirect import checkdirect
from rtm_repair_memodispute_replay import replay as earlier
from rtm_repair_memodispute_verify import panel, select
from rtm_repair_memofollow_verify import direct_scores
from rtm_repair_memosplit_check import check
from rtm_repair_memosplit_features import replay

io, PINS = p.io, p.PINS
DEST = p.file(8220, "verify")


def audit(d, x, h, j):
    args = x["emb"], d["bits"], d["train"]
    eq = np.testing.assert_array_equal
    r = replay(*args, d["trainGroup"])
    for k, f in r.items():
        np.testing.assert_allclose(x[k], f, atol=1e-11, rtol=0)
    prior = earlier(*args)
    eq(r["states"], h["states"][j])
    eq(r["choice"][128:], h["choice"][j])
    eq(r["choice"][128:], prior["choice"])
    profiles = direct_scores(d, x["emb"], np.zeros((256, 4)))[..., 1:]
    mat = checkdirect(*args, prior["choice"], prior["coeff"], profiles)
    np.testing.assert_allclose(mat, h["margins"][j, ..., 9:], rtol=0, atol=1e-10)
    eq(mat > 0, h["actions"][j, ..., 9:])
    raw = x["logits"].reshape(128, 8, 2, 9, 2).transpose(0, 2, 1, 3, 4)
    eq(raw.argmax(-1), h["actions"][j, ..., :9])
    eq(raw[..., 1].astype(float) - raw[..., 0], h["margins"][j, ..., :9])
    eq(np.all(raw[..., 0, :] == raw[..., 5, :]), h["restored"][j])
    eq(np.all(x["generalMax"] == 0), h["general"][j])
    for k in ("top", "kl"):
        eq(x[k], h[k][j])
    mask = r["choice"][:128, None] == (
        4 * d["bits"][:128, :, 4]
        + 2 * (d["bits"][:128, :, 0] != d["bits"][:128, :, 1])
        + (d["bits"][:128, :, 2] != d["bits"][:128, :, 3])
    )
    eq(~mask, x["keep"])
    eq(x["x"][:128, :, 17][mask], 2 * d["train"][mask] - 1)
    eq(x["x"][128:, :, 17], 0)


def report():
    d = io.load(p.DEST, PINS[8215])
    h = io.load(p.file(8218, "policy"), PINS[8218])
    z = io.load(p.file(8219, "score"), PINS[8219])
    for j, name in enumerate(p.MODELS):
        audit(d, io.load(p.file(8216 + j, name), PINS[8216 + j]), h, j)
    group, kind, t = panel(d, en, ko)
    keep, reply, actions = select(h, t)
    for k, v in {
        "group": group,
        "kind": kind,
        "target": t,
        "keep": keep,
        "reply": reply,
    }.items():
        np.testing.assert_equal(v, z[k])
    r = check(actions, t, keep, group, h["restored"], h["general"], z)
    changed = np.count_nonzero(np.diff(h["top"], axis=-1), axis=(1, 2))
    kl = np.array([sum(row) / len(row) for row in h["kl"]])
    passed = (changed <= 1) & (kl <= 0.01)
    np.testing.assert_array_equal(z["generalChanges"], changed)
    np.testing.assert_allclose(z["generalKL"], kl, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(z["preserved"], passed)
    return {
        "run": 8220,
        "registration": p.REG,
        "sources": [PINS[n] for n in range(8215, 8220)],
        "layout": "Rebuild rule masses, training exclusions, direct decisions, paired counts and active preservation gate.",
    }, dict(**r, generalChanges=changed, generalKL=kl, preserved=passed)


if __name__ == "__main__":
    io.save(DEST, *report())
